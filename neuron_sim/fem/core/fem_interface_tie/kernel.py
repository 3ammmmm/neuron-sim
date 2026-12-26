"""Paired FEM surface samples, world-space traction and two volume scatters."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding


class InterfaceSide(NamedTuple):
    point_position: np.ndarray
    point_velocity: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray


class FemInterfaceTie(NamedTuple):
    side_a: InterfaceSide
    side_b: InterfaceSide
    normal_traction: np.ndarray
    tangent_traction: np.ndarray


BINDING = Binding(
    'fem_interface_tie',
    ('position_a', 'velocity_a', 'weights_a', 'position_b', 'velocity_b', 'weights_b', 'normal',
     'area', 'normal_stiffness', 'tangent_stiffness', 'normal_damping', 'tangent_damping', 'active'),
    tuple(f'{field}_{side}' for side in ('a', 'b') for field in InterfaceSide._fields)
    + ('normal_traction', 'tangent_traction'),
)


def _masked(cx, mask, source, default=0.):
    result = cx.binary('fill', source, default)
    for col in range(source.shape[1]):
        cx.issue('copy_if', result.cols(col), source.cols(col), mask)
    return result


def _sample(cx, nodes, weights, state, mask):
    result = cx.temp(len(nodes), 3)
    cx.issue('fill', result, result, 0.)
    for corner in range(3):
        gathered = gather_static(cx, state, nodes[:, corner])
        values = _masked(cx, mask, gathered)
        cx.release(gathered)
        term = _scale(cx, weights.cols(corner), values)
        cx.issue('add', result, result, term)
        cx.release(values)
        cx.release(term)
    return result


def _assemble(cx, count, nodes, weights, force):
    result = cx.temp(count, 3)
    cx.issue('fill', result, result, 0.)
    terms = [_scale(cx, weights.cols(corner), force) for corner in range(3)]
    for point, triangle in enumerate(nodes):
        for node, term in zip(triangle, terms, strict=True):
            dest = result.rows(int(node), 1)
            cx.issue('add', dest, dest, term.rows(point, 1))
    for term in terms:
        cx.release(term)
    return result


def _frame(cx, normal, mask):
    axis = _masked(cx, mask, normal, 1.)
    magnitude = cx.binary('abs', axis)
    cx.issue('neg', magnitude, magnitude)
    peak = cx.temp(axis.shape[0], 1)
    cx.issue('min_cols', peak, magnitude)
    cx.issue('neg', peak, peak)
    cx.release(magnitude)
    for test, threshold, factor in [('lt', 2.**-100, 2.**24), ('ge', 2.**100, 2.**-24)]:
        extreme = cx.binary(test, peak, threshold)
        scale = cx.binary('fill', peak, factor)
        adjust = cx.select(extreme, scale, 1.)
        cx.release(scale)
        cx.release(extreme)
        cx.issue('mul', peak, peak, adjust)
        scaled = _scale(cx, adjust, axis)
        cx.release(adjust)
        cx.release(axis)
        axis = scaled
    inverse = emit_recip(cx, peak)
    cx.release(peak)
    direction = _scale(cx, inverse, axis)
    cx.release(axis)
    cx.release(inverse)
    squared = emit_dot3(cx, direction, direction)
    reciprocal = emit_recip(cx, squared)
    cx.release(squared)
    return direction, reciprocal


def emit(cx, nodes_a, nodes_b, position_a, velocity_a, weights_a, position_b, velocity_b, weights_b,
         normal, area, normal_stiffness, tangent_stiffness, normal_damping, tangent_damping, active):
    """Borrow resident fields and static triangles; return ten owned record tiles."""
    measure = cx.select(active, area, 0.)
    zero = cx.binary('fill', measure, 0.)
    mask = cx.binary('greater', measure, zero)
    cx.release(zero)
    bary_a = _masked(cx, mask, weights_a)
    bary_b = _masked(cx, mask, weights_b)
    location_a = _sample(cx, nodes_a, bary_a, position_a, mask)
    speed_a = _sample(cx, nodes_a, bary_a, velocity_a, mask)
    location_b = _sample(cx, nodes_b, bary_b, position_b, mask)
    speed_b = _sample(cx, nodes_b, bary_b, velocity_b, mask)
    axis, inverse = _frame(cx, normal, mask)

    def split(left, right):
        delta = cx.binary('sub', right, left)
        projection = emit_dot3(cx, axis, delta)
        cx.issue('mul', projection, projection, inverse)
        along = _scale(cx, projection, axis)
        cx.release(projection)
        cx.issue('sub', delta, delta, along)
        return along, delta

    def load(stiffness, damping, gap, speed):
        elastic = cx.select(mask, stiffness, 0.)
        viscous = cx.select(mask, damping, 0.)
        result = _scale(cx, elastic, gap)
        drag = _scale(cx, viscous, speed)
        cx.issue('add', result, result, drag)
        for tile in (elastic, viscous, gap, speed, drag):
            cx.release(tile)
        return result

    opening, slip = split(location_a, location_b)
    rate, sliding = split(speed_a, speed_b)
    cx.release(axis)
    cx.release(inverse)
    normal_load = load(normal_stiffness, normal_damping, opening, rate)
    tangent_load = load(tangent_stiffness, tangent_damping, slip, sliding)
    total = cx.binary('add', normal_load, tangent_load)
    force_a = _scale(cx, measure, total)
    negative = cx.binary('neg', force_a)
    force_b = _masked(cx, mask, negative)
    for tile in (negative, total, measure, mask):
        cx.release(tile)
    volume_a = _assemble(cx, position_a.shape[0], nodes_a, bary_a, force_a)
    volume_b = _assemble(cx, position_b.shape[0], nodes_b, bary_b, force_b)
    cx.release(bary_a)
    cx.release(bary_b)
    return location_a, speed_a, force_a, volume_a, location_b, speed_b, force_b, volume_b, normal_load, tangent_load


def _record(fields):
    return FemInterfaceTie(InterfaceSide(*fields[:4]), InterfaceSide(*fields[4:8]), *fields[8:])


class TieKernel(Kernel):
    def run(self, data):
        chunks = [self.simulate_batch(*args) for args in self.batches(data)]
        fields = [np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:data.nenv]
                  for parts in zip(*chunks, strict=True)]
        return _record(fields)


def build(count_a, nodes_a, count_b, nodes_b, G=1):
    """Specialize only to volume widths and paired triangle connectivity."""
    nodes_a, nodes_b = np.asarray(nodes_a), np.asarray(nodes_b)
    if nodes_a.ndim != 2 or nodes_a.shape[1] != 3 or nodes_a.shape != nodes_b.shape:
        raise ValueError('expected paired triangle indices (point, 3)')
    if nodes_a.dtype.kind not in 'iu' or nodes_b.dtype.kind not in 'iu':
        raise TypeError('expected integer triangle indices')
    points = len(nodes_a)
    cx = Context(G)
    rows = (count_a, count_a, points, count_b, count_b, points, points)
    inputs = [cx.temp(size, 3) for size in rows] + [cx.temp(points, 1) for _ in range(5)]
    inputs.append(cx.temp(points, 1, nl.int32))
    outputs = emit(cx, nodes_a.clip(0, count_a - 1), nodes_b.clip(0, count_b - 1), *inputs)
    indices = tuple(tile.slot for tile in outputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(position_a, velocity_a, weights_a, position_b, velocity_b, weights_b, normal, area,
               normal_stiffness, tangent_stiffness, normal_damping, tangent_damping, active):
        args = (position_a, velocity_a, weights_a, position_b, velocity_b, weights_b, normal, area,
                normal_stiffness, tangent_stiffness, normal_damping, tangent_damping, active)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        execute_ops(slots, ops)
        results = []
        for index in indices:
            output = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    return TieKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                     kernel, shapes[:len(inputs)], (np.float32,) * (len(inputs) - 1) + (np.int32,))


def prepare(position_a, velocity_a, nodes_a, weights_a, position_b, velocity_b, nodes_b, weights_b,
            normal, area, normal_stiffness, tangent_stiffness, normal_damping, tangent_damping, *, active=True):
    """Validate the live domain and broadcast inputs without evaluating interface physics."""
    shape = (len(position_a), len(nodes_a))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean active mask')
    data = SimpleNamespace(nenv=shape[0], active=active)
    scalars = area, normal_stiffness, tangent_stiffness, normal_damping, tangent_damping
    for name, value in zip(BINDING.reads[7:12], scalars, strict=True):
        field = np.broadcast_to(np.asarray(value, np.float32), shape)
        valid = field[active]
        if not np.isfinite(valid).all() or (valid < 0).any():
            raise ValueError(f'expected finite nonnegative {name}')
        setattr(data, name, field)
        if name == 'area':
            active = active & (field != 0)
    data.normal = np.broadcast_to(np.asarray(normal, np.float32), (*shape, 3))
    axes = data.normal[active]
    if not np.isfinite(axes).all() or (axes == 0).all(axis=1).any():
        raise ValueError('expected finite nonzero interface normals')
    for side, position, velocity, nodes, weights in [('a', position_a, velocity_a, nodes_a, weights_a),
                                                     ('b', position_b, velocity_b, nodes_b, weights_b)]:
        if position.ndim != 3 or position.shape[::2] != (shape[0], 3) or velocity.shape != position.shape:
            raise ValueError('expected matching states (env, node, 3)')
        if position.dtype != np.float32 or velocity.dtype != np.float32:
            raise TypeError('expected float32 states')
        nodes = np.asarray(nodes)
        if nodes.shape != (shape[1], 3):
            raise ValueError('expected paired triangle indices (point, 3)')
        if nodes.dtype.kind not in 'iu':
            raise TypeError('expected integer triangle indices')
        indices = nodes[active.any(axis=0)]
        if (indices < 0).any() or (indices >= position.shape[1]).any():
            raise IndexError('interface node out of range')
        bary = np.broadcast_to(np.asarray(weights, np.float32), (*shape, 3))
        live = bary[active]
        if not ((live >= 0) & (live <= 1)).all() or (abs(live.sum(1) - 1) > 3 * np.finfo(np.float32).eps).any():
            raise ValueError('expected barycentric weights summing to one')
        setattr(data, 'position_' + side, position)
        setattr(data, 'velocity_' + side, velocity)
        setattr(data, 'weights_' + side, bary)
    return data


def fem_interface_tie(position_a, velocity_a, nodes_a, weights_a, position_b, velocity_b, nodes_b, weights_b,
                      normal, area, normal_stiffness, tangent_stiffness, normal_damping, tangent_damping,
                      *, active=True, G=1):
    data = prepare(position_a, velocity_a, nodes_a, weights_a, position_b, velocity_b, nodes_b, weights_b,
                   normal, area, normal_stiffness, tangent_stiffness, normal_damping, tangent_damping, active=active)
    if not data.nenv or not len(nodes_a):
        sizes = [len(nodes_a)] * 10
        sizes[3], sizes[7] = position_a.shape[1], position_b.shape[1]
        return _record([np.zeros((data.nenv, size, 3), np.float32) for size in sizes])
    return build(position_a.shape[1], nodes_a, position_b.shape[1], nodes_b, G).run(data)
