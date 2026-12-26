"""Runtime cable-to-body heat exchange on resident, environment-partitioned tiles."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.ray_prim.kernel import _Work
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, make_data_class


class CableRigidHeat(NamedTuple):
    node_temperature: np.ndarray
    body_temperature: np.ndarray
    heat_rate: np.ndarray
    node_heat: np.ndarray
    body_heat: np.ndarray
    external_heat: np.ndarray


BINDING = Binding('cable_rigid_heat', ('node_temperature', 'body_temperature', 'node_capacity', 'body_capacity',
                                       'joints', 'contact_length', 'resistance', 'dt', 'active', 'node_fixed',
                                       'body_fixed'), CableRigidHeat._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes[2:])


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


def bind(node_temperature, body_temperature, node_capacity, body_capacity, joints, contact_length, resistance,
         dt, *, active=True, node_fixed=False, body_fixed=False, edges=None):
    """Validate and broadcast logical input ports; keep all selectors dynamic."""
    if (node_temperature.ndim != 2 or body_temperature.ndim != 2
            or len(node_temperature) != len(body_temperature)):
        raise ValueError('expected matching environment axes')
    if node_temperature.dtype != np.float32 or body_temperature.dtype != np.float32:
        raise TypeError('expected float32 temperatures')
    joints = np.asarray(joints)
    if joints.ndim not in (2, 3) or joints.shape[-1] != 2 or joints.dtype.kind not in 'iu':
        raise ValueError('expected integer (node, body) pairs')
    nenv, nnode = node_temperature.shape
    nbody = body_temperature.shape[1]
    shape = (nenv, joints.shape[-2])
    joints = np.broadcast_to(joints, (*shape, 2))

    def mask(value, target):
        view = np.broadcast_to(value, target)
        if view.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        return view

    def real(value, target):
        return np.broadcast_to(np.asarray(value, np.float32), target)

    active = mask(active, shape)
    node, body = joints[active].T
    if (node < 0).any() or (node >= nnode).any() or (body < 0).any() or (body >= nbody).any():
        raise ValueError('invalid active joint index')
    if edges is not None:
        edges = np.asarray(edges)
        if (edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu'
                or (edges < 0).any() or (edges >= nnode).any()):
            raise ValueError('invalid cable edges')
        degree = [0] * nnode
        for index in edges.flat:
            degree[index] += 1
        if any(degree[index] != 1 for index in node):
            raise ValueError('only cable ends can be joined')
    length, resistance, dt = real(contact_length, shape), real(resistance, shape), real(dt, (nenv,))
    if (not all(np.isfinite(value).all() for value in (length[active], resistance[active], dt))
            or (length[active] < 0).any() or (resistance[active] <= 0).any() or (dt < 0).any()):
        raise ValueError('invalid contact length, resistance or time step')

    def endpoint(temperature, capacity, fixed):
        capacity, fixed = real(capacity, temperature.shape), mask(fixed, temperature.shape)
        if (not np.isfinite(temperature).all() or not np.isfinite(capacity).all()
                or (capacity < 0).any() or (capacity[~fixed] == 0).any()):
            raise ValueError('expected finite temperatures and positive free capacities')
        return capacity, fixed

    node_capacity, node_fixed = endpoint(node_temperature, node_capacity, node_fixed)
    body_capacity, body_fixed = endpoint(body_temperature, body_capacity, body_fixed)
    data = _Data(nenv, np.float32, node_temperature, body_temperature, node_capacity, body_capacity, joints,
                 length, resistance, dt, active, node_fixed, body_fixed, np.empty(shape, np.float32),
                 np.empty_like(node_temperature), np.empty_like(body_temperature), np.empty_like(dt))
    return HeatSpec(nnode, nbody, shape[1]), data


def _sum_rows(cx, values):
    total = cx.binary('fill', values.rows(0, 1), 0.)
    for index in range(values.shape[0]):
        cx.issue('add', total, total, values.rows(index, 1))
    return total


def _gather(work, side, column, conductance):
    """Share each endpoint's capacity among all its incident slots."""
    cx = work.cx
    fields = cx.fields
    initial = fields[side + '_temperature']
    free = work.op('lt', fields[side + '_fixed'], 1.)
    inverse = work.keep(emit_recip_or(cx, fields[side + '_capacity'], free, 0.))
    ids = fields['joints'].cols(column)
    temperature = work.op('fill', conductance, 0.)
    decay = work.op('fill', conductance, 0.)
    masks = []
    for index in range(initial.shape[0]):
        local = _Work(cx)
        match = local.op('mul', local.op('ge', ids, index), local.op('lt', ids, index + 1))
        mask = work.select(fields['active'], match, 0.)
        masks.append(mask)
        total = local.keep(_sum_rows(cx, local.select(mask, conductance, 0.)))
        cx.issue('mul', total, total, inverse.rows(index, 1))
        cx.issue('add', decay, decay, local.op('mul_rows', mask, total))
        cx.issue('add', temperature, temperature, local.op('mul_rows', mask, initial.rows(index, 1)))
        local.finish()
    return temperature, decay, inverse, masks


def _factor(cx, decay):
    """Evaluate -expm1(-x)/x, including the analytic limit at zero."""
    work = _Work(cx)
    small = work.op('le', decay, 0.5)
    argument = work.select(small, decay, 0.)
    series = work.op('fill', decay, 1 / 362880)
    for coefficient in (-1 / 40320, 1 / 5040, -1 / 720, 1 / 120, -1 / 24, 1 / 6, -0.5, 1.):
        cx.issue('mul', series, series, argument)
        cx.issue('offset', series, series, coefficient)
    exponential = work.keep(emit_exp(cx, work.op('neg', decay)))
    numerator = work.op('sub', work.op('fill', decay, 1.), exponential)
    denominator = work.op('copy', decay)
    cx.issue('copy_if', denominator, work.op('fill', decay, 1.), small)
    quotient = work.op('mul', numerator, work.recip(denominator))
    result = cx.select(small, series, quotient)
    work.finish()
    return result


def _commit(work, side, energy, inverse, masks):
    cx = work.cx
    initial = cx.fields[side + '_temperature']
    fixed = cx.fields[side + '_fixed']
    heat = cx.temp(*initial.shape)
    for index, mask in enumerate(masks):
        contribution = cx.select(mask, energy, 0.)
        total = _sum_rows(cx, contribution)
        cx.issue('copy', heat.rows(index, 1), total)
        cx.release(total)
        cx.release(contribution)
    updated = work.op('add', initial, work.op('mul', heat, inverse))
    moving = work.op('mask_bits', heat, 0x7fffffff)
    result = cx.select(moving, updated, initial)
    cx.issue('copy_if', result, initial, fixed)
    cx.fields[side + '_temperature'] = result
    cx.fields[side + '_heat'] = heat
    return work.keep(_sum_rows(cx, work.select(fixed, heat, 0.)))


def emit(cx, model, constants=()):
    fields = cx.fields
    if not (model.nslot and model.nnode and model.nbody):
        for side in ('node', 'body'):
            if side + '_temperature' not in fields:
                continue
            initial = fields[side + '_temperature']
            fields[side + '_temperature'] = cx.binary('copy', initial)
            fields[side + '_heat'] = cx.binary('fill', initial, 0.)
        if model.nslot:
            fields['heat_rate'] = cx.temp(model.nslot, 1)
            cx.issue('fill', fields['heat_rate'], fields['heat_rate'], 0.)
        supply = cx.temp(1, 1)
        cx.issue('fill', supply, supply, 0.)
        cx.issue('neg', supply, supply)
        fields['external_heat'] = supply
        return
    work = _Work(cx)
    length = work.select(fields['active'], fields['contact_length'], 0.)
    resistance = work.select(fields['active'], fields['resistance'], 1.)
    conductance = work.keep(emit_div(cx, length, resistance))
    node, left, node_inv, node_masks = _gather(work, 'node', 0, conductance)
    body, right, body_inv, body_masks = _gather(work, 'body', 1, conductance)
    decay = work.op('mul_rows', work.op('add', left, right), fields['dt'])
    flux = work.op('mul', conductance, work.op('sub', body, node))
    rate = work.op('mul', flux, work.keep(_factor(cx, decay)))
    enabled = work.op('mul_rows', work.op('copy', fields['active']), fields['dt'])
    fields['heat_rate'] = cx.select(work.op('mask_bits', enabled, 0x7fffffff), rate, 0.)
    energy = work.op('mul_rows', fields['heat_rate'], fields['dt'])
    nodes = _commit(work, 'node', energy, node_inv, node_masks)
    bodies = _commit(work, 'body', work.op('neg', energy), body_inv, body_masks)
    fields['external_heat'] = cx.binary('neg', work.op('add', nodes, bodies))
    work.finish()


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    nodes, bodies, slots = model.nnode, model.nbody, model.nslot
    connected = nodes and bodies and slots
    sizes = dict(zip(BINDING.reads, (nodes, bodies, nodes, bodies, slots, slots, slots, 1, slots, nodes, bodies),
                     strict=True))
    sizes.update(heat_rate=slots, node_heat=nodes, body_heat=bodies, external_heat=1)
    reads = BINDING.reads if connected else tuple(name for name in BINDING.reads[:2] if sizes[name]) or ('dt',)
    writes = tuple(name for name in BINDING.writes if sizes[name])
    integer = ('joints', 'active', 'node_fixed', 'body_fixed')
    for name in reads:
        dtype = nl.int32 if name in integer else nl.float32
        cx.fields[name] = cx.temp(sizes[name], 2 if name == 'joints' else 1, dtype)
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
    def kernel(node_temperature, body_temperature, node_capacity, body_capacity, joints, contact_length,
               resistance, dt, active, node_fixed, body_fixed):
        return launch((node_temperature, body_temperature, node_capacity, body_capacity, joints, contact_length,
                       resistance, dt, active, node_fixed, body_fixed))

    @nki.jit
    def empty(node_temperature, body_temperature):
        return launch((node_temperature, body_temperature))

    @nki.jit
    def one_port(source):
        return launch((source,))

    function = kernel if connected else (empty if len(reads) == 2 else one_port)
    types = tuple(np.int32 if name in integer else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        function, shapes[:len(reads)], types, reads, writes)


def run(*args, **kwargs):
    model, data = bind(*args, **kwargs)
    result, _ = _conv.run_segment(model, data, BINDING.segment)
    return CableRigidHeat(*(getattr(result, name) for name in BINDING.writes))
