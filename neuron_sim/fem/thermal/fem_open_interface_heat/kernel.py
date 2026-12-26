"""Dynamic heat exchange between two independently bound FEM meshes."""

from collections import namedtuple
from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding(
    'fem_open_interface_heat',
    ('nodes_a', 'weights_a', 'temperature_a', 'capacity_a', 'nodes_b', 'weights_b', 'temperature_b', 'capacity_b',
     'opening', 'damage', 'area', 'resistance', 'dt', 'cutoff', 'residual'),
    ('point_temperature_a', 'point_temperature_b', 'effective_area', 'conductance', 'pair_heat',
     'nodal_heat_a', 'nodal_heat_b', 'temperature_a', 'temperature_b'),
)
FemOpenInterfaceHeat = namedtuple('FemOpenInterfaceHeat', BINDING.writes)


def _divide(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)


def _sample(cx, nodes, weights, temperature):
    pairs, width = nodes.shape
    values = cx.temp(pairs, width)
    cx.issue('fill', values, values, 0.)
    masks = []
    for node in range(temperature.shape[0]):
        mask = cx.binary('ge', nodes, node)
        upper = cx.binary('le', nodes, node)
        cx.issue('mul', mask, mask, upper)
        cx.release(upper)
        masks.append(mask)
        for local in range(width):
            term = cx.binary('mul_rows', mask.cols(local), temperature.rows(node, 1))
            cx.issue('add', values.cols(local), values.cols(local), term)
            cx.release(term)
    valid = cx.binary('ge', nodes, 0)
    active_weights = cx.select(valid, weights, 0.)
    cx.release(valid)
    delta = cx.temp(pairs, 1)
    point = cx.temp(pairs, 1)
    cx.issue('fill', point, point, 0.)
    for local in range(1, width):
        cx.issue('sub', delta, values.cols(local), values.cols(0))
        cx.issue('mul', delta, delta, active_weights.cols(local))
        cx.issue('add', point, point, delta)
    cx.issue('add', point, point, values.cols(0))
    cx.release(values)
    cx.release(delta)
    return point, masks, active_weights


def _commit(cx, masks, weights, temperature, capacity, heat):
    pairs, width = weights.shape
    contributions = cx.temp(pairs, width)
    for local in range(width):
        cx.issue('mul', contributions.cols(local), heat, weights.cols(local))
    nodal = cx.temp(*temperature.shape)
    cx.issue('fill', nodal, nodal, 0.)
    for node, mask in enumerate(masks):
        selected = cx.binary('mul', mask, contributions)
        cx.release(mask)
        total = nodal.rows(node, 1)
        for pair in range(pairs):
            for local in range(width):
                cx.issue('add', total, total, selected.rows(pair, 1).cols(local))
        cx.release(selected)
    cx.release(contributions)
    magnitude = cx.binary('abs', nodal)
    idle = cx.binary('le', magnitude, 0.)
    cx.release(magnitude)
    zero_capacity = cx.binary('le', capacity, 0.)
    one = cx.binary('fill', capacity, 1.)
    safe = cx.select(zero_capacity, one, capacity)
    cx.release(one)
    cx.release(zero_capacity)
    change = _divide(cx, nodal, safe)
    cx.release(safe)
    updated = cx.binary('add', temperature, change)
    cx.issue('copy_if', updated, temperature, idle)
    cx.release(change)
    cx.release(idle)
    return nodal, updated


def emit(cx, nodes_a, weights_a, temperature_a, capacity_a, nodes_b, weights_b, temperature_b, capacity_b,
         opening, damage, area, resistance, dt, cutoff, residual):
    """Sample both initial states before scattering signed energy in binding order."""
    point_a, masks_a, active_a = _sample(cx, nodes_a, weights_a, temperature_a)
    point_b, masks_b, active_b = _sample(cx, nodes_b, weights_b, temperature_b)
    positive = cx.binary('ge', opening, 0.)
    gap = cx.select(positive, opening, 0.)
    cx.release(positive)
    engaged = cx.binary('greater', cutoff, gap)
    for nodes in (nodes_a, nodes_b):
        bound = cx.binary('ge', nodes.cols(0), 0)
        cx.issue('mul', engaged, engaged, bound)
        cx.release(bound)
    cx.issue('sub', gap, cutoff, gap)
    remaining = cx.select(engaged, gap, 0.)
    cx.release(engaged)
    cx.release(gap)
    effective = _divide(cx, remaining, cutoff)
    cx.release(remaining)
    cx.issue('mul', effective, effective, area)
    intact = cx.binary('fill', damage, 1.)
    cx.issue('sub', intact, intact, damage)
    retained = cx.binary('mul', damage, residual)
    cx.issue('add', intact, intact, retained)
    cx.release(retained)
    cx.issue('mul', intact, effective, intact)
    conductance = _divide(cx, intact, resistance)
    cx.release(intact)
    heat = cx.binary('mul_rows', conductance, dt)
    difference = cx.binary('sub', point_a, point_b)
    cx.issue('mul', heat, heat, difference)
    cx.release(difference)
    outgoing = cx.binary('neg', heat)
    nodal_a, updated_a = _commit(cx, masks_a, active_a, temperature_a, capacity_a, outgoing)
    cx.release(active_a)
    cx.release(outgoing)
    nodal_b, updated_b = _commit(cx, masks_b, active_b, temperature_b, capacity_b, heat)
    cx.release(active_b)
    return FemOpenInterfaceHeat(point_a, point_b, effective, conductance, heat, nodal_a, nodal_b, updated_a, updated_b)


def _side(side, nenv, pairs, width, count):
    if side.temperature.dtype != np.float32:
        raise TypeError('expected float32 temperature')
    if side.temperature.shape != (nenv, count) or not np.isfinite(side.temperature).all():
        raise ValueError('expected finite temperature (env, node)')
    nodes = np.asarray(side.nodes)
    if nodes.ndim not in (2, 3) or nodes.shape[-2:] != (pairs, width) or nodes.dtype.kind not in 'iu':
        raise ValueError('expected integer bindings matching the built mesh')
    nodes = np.broadcast_to(nodes, (nenv, pairs, width))
    if (nodes >= count).any() or ((nodes < 0) & ~(nodes == -1).all(axis=-1, keepdims=True)).any():
        raise IndexError('interface node out of range')
    weights = np.broadcast_to(np.asarray(side.weights, np.float32), nodes.shape)
    capacity = np.broadcast_to(np.asarray(side.capacity, np.float32), side.temperature.shape)
    if not np.isfinite(capacity).all() or (capacity < 0).any():
        raise ValueError('expected finite nonnegative capacity')
    if not count:
        return nodes, weights, np.zeros((nenv, 1), np.float32), np.ones((nenv, 1), np.float32)
    return nodes, weights, side.temperature, capacity


@dataclass(kw_only=True)
class HeatKernel(Kernel):
    counts: tuple

    def inputs(self, side_a, side_b, opening, damage, area, resistance, dt, *, cutoff, residual=0):
        nenv = len(side_a.temperature)
        pairs = self.shapes[0][2]
        fields = []
        for offset, side, count in zip((0, 4), (side_a, side_b), self.counts, strict=True):
            fields.extend(_side(side, nenv, pairs, self.shapes[offset][3], count))
        values = (opening, damage, area, resistance, dt, cutoff, residual)
        for name, value in zip(self.reads[8:], values, strict=True):
            shape = (nenv,) if name == 'dt' else (nenv, pairs)
            fields.append(np.broadcast_to(np.asarray(value, np.float32), shape))
        data = SimpleNamespace(nenv=nenv, **dict(zip(self.reads, fields, strict=True)))
        for field in (data.opening, data.cutoff, data.area, data.dt, data.damage, data.residual):
            if not np.isfinite(field).all():
                raise ValueError('expected finite interface parameters')
        if (data.cutoff <= 0).any() or not (data.resistance > 0).all() or (data.area < 0).any() or (data.dt < 0).any():
            raise ValueError('expected positive cutoff and resistance, nonnegative area and dt')
        for field in (data.damage, data.residual):
            if ((field < 0) | (field > 1)).any():
                raise ValueError('expected damage and residual in [0, 1]')
        return data

    def run(self, *args, **kwargs):
        data = self.inputs(*args, **kwargs)
        pairs = self.shapes[0][2]
        sizes = (pairs,) * 5 + self.counts * 2
        result = FemOpenInterfaceHeat(*(np.empty((data.nenv, size), np.float32) for size in sizes))
        width = 128 * self.G
        for index, batch in enumerate(self.batches(data)):
            for target, tile in zip(result, self.simulate_batch(*batch), strict=True):
                chunk = target[index * width:(index + 1) * width]
                chunk[:] = tile.reshape(width, -1)[:len(chunk), :target.shape[1]]
        for heat, capacity in ((result.nodal_heat_a, data.capacity_a), (result.nodal_heat_b, data.capacity_b)):
            if ((heat != 0) & (capacity == 0)).any():
                raise ValueError('expected positive capacity wherever heat is exchanged')
        return result


def build(side_a, side_b, G=1):
    """Specialize only to mesh sizes; bindings and material data remain dynamic."""
    cx = Context(G)
    inputs = []
    pairs = np.shape(side_a.nodes)[-2]
    counts = (side_a.temperature.shape[1], side_b.temperature.shape[1])
    for side, size in zip((side_a, side_b), counts, strict=True):
        rows, width = np.shape(side.nodes)[-2:]
        count = max(1, size)
        if rows != pairs or not width or not pairs:
            raise ValueError('expected matching nonempty pair tables')
        inputs.extend((cx.temp(pairs, width, nl.int32), cx.temp(pairs, width), cx.temp(count, 1), cx.temp(count, 1)))
    inputs.extend(cx.temp(1 if name == 'dt' else pairs, 1) for name in BINDING.reads[8:])
    indices = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(nodes_a, weights_a, temperature_a, capacity_a, nodes_b, weights_b, temperature_b, capacity_b,
               opening, damage, area, resistance, dt, cutoff, residual):
        fields = (nodes_a, weights_a, temperature_a, capacity_a, nodes_b, weights_b, temperature_b, capacity_b,
                  opening, damage, area, resistance, dt, cutoff, residual)
        slots = [nl.ndarray(shape, dtype=dtypes[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        for idx, field in enumerate(fields):
            nisa.dma_copy(dst=slots[idx], src=field)
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    types = tuple(np.int32 if name.startswith('nodes_') else np.float32 for name in BINDING.reads)
    return HeatKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:len(inputs)], types, counts=counts)


def fem_open_interface_heat(side_a, side_b, opening, damage, area, resistance, dt, *, cutoff, residual=0, G=1):
    if np.shape(side_a.nodes)[-2] == np.shape(side_b.nodes)[-2] == 0:
        initial = (side_a.temperature, side_b.temperature)
        if any(field.dtype != np.float32 for field in initial):
            raise TypeError('expected float32 temperature')
        if len(initial[0]) != len(initial[1]):
            raise ValueError('expected matching environment counts')
        empty = [np.empty((len(initial[0]), 0), np.float32) for _ in range(5)]
        return FemOpenInterfaceHeat(*empty, *(np.zeros_like(field) for field in initial),
                                    *(field.copy() for field in initial))
    return build(side_a, side_b, G).run(side_a, side_b, opening, damage, area, resistance, dt,
                                        cutoff=cutoff, residual=residual)
