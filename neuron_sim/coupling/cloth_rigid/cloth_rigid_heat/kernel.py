"""Centroid heat exchange with runtime triangle and rigid-body selectors."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.ray_prim.kernel import _Work
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class ClothRigidHeat(NamedTuple):
    binding_heat: np.ndarray
    node_heat: np.ndarray
    body_heat: np.ndarray
    temperature: np.ndarray
    body_temperature: np.ndarray


class ClothRigidHeatFixed(NamedTuple):
    binding_heat: np.ndarray
    node_heat: np.ndarray
    body_heat: np.ndarray
    temperature: np.ndarray
    body_temperature: np.ndarray
    node_fixed_heat: np.ndarray
    body_fixed_heat: np.ndarray


BINDING = Binding('cloth_rigid_heat', ('temperature', 'body_temperature', 'position', 'capacity', 'body_capacity',
                                       'bindings', 'weight', 'resistance', 'dt', 'active', 'node_fixed', 'body_fixed'),
                  ClothRigidHeatFixed._fields)
_Data = make_data_class(tuple(dict.fromkeys(BINDING.reads + BINDING.writes)))


@dataclass(frozen=True)
class HeatSpec:
    nnode: int
    nbody: int
    nslot: int
    _kernels: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def bind(position, temperature, capacity, body_temperature, body_capacity, bindings, weight, resistance, dt,
         *, active=True, node_fixed=None, body_fixed=None):
    """Validate logical ports and broadcast them without resolving attachments."""
    if any(value.dtype != np.float32 for value in (position, temperature, body_temperature)):
        raise TypeError('expected float32 states')
    if (temperature.ndim != 2 or position.shape != (*temperature.shape, 3) or body_temperature.ndim != 2
            or len(body_temperature) != len(temperature)):
        raise ValueError('inconsistent state shapes')
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 4 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (binding, 4) indices')
    nenv, nnode = temperature.shape
    model = HeatSpec(nnode, body_temperature.shape[1], len(bindings))
    shape = (nenv, model.nslot)

    def mask(value, target):
        result = np.broadcast_to(value, target)
        if result.dtype != np.bool_:
            raise TypeError('expected boolean mask')
        return result

    def real(value, target):
        return np.broadcast_to(np.asarray(value, np.float32), target)

    active = mask(active, shape)
    bindings = np.broadcast_to(bindings, (*shape, 4))
    enabled = bindings[active]
    if (enabled < 0).any() or (enabled[:, :3] >= nnode).any() or (enabled[:, 3] >= model.nbody).any():
        raise IndexError('active binding index out of range')
    first, second, third = enabled[:, :3].T
    if ((first == second) | (second == third) | (third == first)).any():
        raise ValueError('expected distinct vertices')
    capacity, body_capacity = real(capacity, temperature.shape), real(body_capacity, body_temperature.shape)
    weight, resistance, dt = real(weight, shape), real(resistance, shape), real(dt, (nenv,))
    if not all(np.isfinite(value).all() for value in (position, temperature, body_temperature, capacity,
                                                      body_capacity, weight[active], resistance[active], dt)):
        raise ValueError('expected finite inputs')
    if (capacity <= 0).any() or (body_capacity <= 0).any() or (resistance[active] <= 0).any():
        raise ValueError('expected positive capacities and resistance')
    if (dt < 0).any() or ((weight[active] < 0) | (weight[active] > 1)).any():
        raise ValueError('invalid dt or contact fraction')
    nodes = mask(False if node_fixed is None else node_fixed, temperature.shape)
    bodies = mask(False if body_fixed is None else body_fixed, body_temperature.shape)
    data = _Data(nenv, np.float32, temperature, body_temperature, position, capacity, body_capacity, bindings,
                 weight, resistance, dt, active, nodes, bodies, np.empty(shape, np.float32), np.empty_like(temperature),
                 np.empty_like(body_temperature), np.empty_like(temperature), np.empty_like(body_temperature))
    return model, data


def _gather(work, column, sources, masks):
    cx = work.cx
    ids = cx.fields['bindings'].cols(column)
    outputs = [work.op('fill', ids, 0.) for source in sources]
    for index in range(sources[0].shape[0]):
        local = _Work(cx)
        match = local.op('mul', local.op('ge', ids, index), local.op('lt', ids, index + 1))
        for result, source in zip(outputs, sources, strict=True):
            cx.issue('add', result, result, local.op('mul_rows', match, source.rows(index, 1)))
        if index == len(masks):
            masks.append(work.keep(match))
            local.finish(match)
        else:
            cx.issue('add', masks[index], masks[index], match)
            local.finish()
    return outputs


def _advance(cx, side, name, capacity, masks, energy):
    initial = cx.fields[name]
    fixed = cx.fields[side + '_fixed']
    gain = cx.binary('fill', initial, 0.)
    for index, mask in enumerate(masks):
        contribution = cx.select(mask, energy, 0.)
        target = gain.rows(index, 1)
        for slot in range(energy.shape[0]):
            cx.issue('add', target, target, contribution.rows(slot, 1))
        cx.release(contribution)
    free = cx.binary('lt', fixed, 1.)
    safe = cx.select(free, cx.fields[capacity], 1.)
    cx.release(free)
    delta = emit_div(cx, gain, safe)
    cx.release(safe)
    cx.issue('add', delta, initial, delta)
    moving = cx.binary('mask_bits', gain, 0x7fffffff)
    updated = cx.select(moving, delta, initial)
    cx.issue('copy_if', updated, initial, fixed)
    cx.release(moving)
    cx.issue('neg', delta, gain)
    cx.fields[side + '_fixed_heat'] = cx.select(fixed, delta, 0.)
    cx.release(delta)
    cx.fields[side + '_heat'] = gain
    cx.fields[name] = updated


def emit(cx, model, constants=()):
    fields = cx.fields
    if not (model.nslot and model.nnode and model.nbody):
        for side, name in (('node', 'temperature'), ('body', 'body_temperature')):
            if name in fields:
                fields[name] = cx.binary('copy', fields[name])
                zero = cx.binary('fill', fields[name], 0.)
                fields[side + '_heat'] = zero
                negative = cx.binary('neg', zero)
                fields[side + '_fixed_heat'] = cx.select(fields[side + '_fixed'], negative, 0.)
                cx.release(negative)
        if model.nslot:
            heat = cx.temp(model.nslot, 1)
            cx.issue('fill', heat, heat, 0.)
            fields['binding_heat'] = heat
        return
    work = _Work(cx)
    body_masks = []
    body, = _gather(work, 3, [fields['body_temperature']], body_masks)
    sources = [fields['temperature'], *(fields['position'].cols(axis) for axis in range(3))]
    points, node_masks = [], []
    gap = work.op('fill', body, 0.)
    for corner in range(3):
        temperature, *coords = _gather(work, corner, sources, node_masks)
        point = work.keep(cx.temp(model.nslot, 3))
        for axis, coord in enumerate(coords):
            cx.issue('copy', point.cols(axis), coord)
        points.append(point)
        cx.issue('add', gap, gap, work.op('sub', body, temperature))
    cx.issue('scale', gap, gap, 1 / 3)
    normal = work.keep(emit_cross(cx, work.op('sub', points[1], points[0]), work.op('sub', points[2], points[0])))
    squared = work.keep(emit_dot3(cx, normal, normal))
    safe = work.select(squared, squared, 1.)
    length = work.op('mul', squared, work.keep(emit_rsqrt(cx, safe)))
    area_dt = work.op('mul_rows', work.op('scale', length, 0.5), fields['dt'])
    weight = work.select(fields['active'], fields['weight'], 0.)
    resistance = work.select(fields['active'], fields['resistance'], 1.)
    factor = work.keep(emit_div(cx, work.op('mul', area_dt, weight), resistance))
    heat = cx.select(fields['active'], work.op('mul', factor, gap), 0.)
    fields['binding_heat'] = heat
    _advance(cx, 'node', 'temperature', 'capacity', node_masks, work.op('scale', heat, 1 / 3))
    _advance(cx, 'body', 'body_temperature', 'body_capacity', body_masks, work.op('neg', heat))
    work.finish()


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    nodes, bodies, slots = model.nnode, model.nbody, model.nslot
    sizes = dict(zip(BINDING.reads, (nodes, bodies, nodes, nodes, bodies, slots, slots, slots, 1, slots, nodes, bodies),
                     strict=True))
    sizes.update(binding_heat=slots, node_heat=nodes, body_heat=bodies, node_fixed_heat=nodes, body_fixed_heat=bodies)
    connected = nodes and bodies and slots
    idle = ('temperature', 'body_temperature', 'node_fixed', 'body_fixed')
    reads = BINDING.reads if connected else tuple(name for name in idle if sizes[name]) or ('dt',)
    writes = tuple(name for name in BINDING.writes if sizes[name])
    integer = ('bindings', 'active', 'node_fixed', 'body_fixed')
    for name in reads:
        width = {'position': 3, 'bindings': 4}.get(name, 1)
        cx.fields[name] = cx.temp(sizes[name], width, nl.int32 if name in integer else nl.float32)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] = len(reads) + len(writes)

    def launch(inputs):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=tiles[index], src=source)
        _conv.execute_ops(tiles, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(temperature, body_temperature, position, capacity, body_capacity, bindings, weight, resistance,
               dt, active, node_fixed, body_fixed):
        return launch((temperature, body_temperature, position, capacity, body_capacity, bindings, weight, resistance,
                       dt, active, node_fixed, body_fixed))

    @nki.jit
    def empty(temperature, body_temperature, node_fixed, body_fixed):
        return launch((temperature, body_temperature, node_fixed, body_fixed))

    @nki.jit
    def one_side(temperature, fixed):
        return launch((temperature, fixed))

    @nki.jit
    def one_port(source):
        return launch((source,))

    function = kernel if connected else {4: empty, 2: one_side, 1: one_port}[len(reads)]
    types = tuple(np.int32 if name in integer else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        function, shapes[:len(reads)], types, reads, writes)


def run(*args, **kwargs):
    model, data = bind(*args, **kwargs)
    result, _ = _conv.run_segment(model, data, BINDING.segment)
    fixed = kwargs.get('node_fixed') is not None or kwargs.get('body_fixed') is not None
    record = ClothRigidHeatFixed if fixed else ClothRigidHeat
    return record(*(getattr(result, name) for name in record._fields))
