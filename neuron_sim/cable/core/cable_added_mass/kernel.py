"""Runtime transverse cable inertia and independent 3x3 node solves."""

from math import isfinite
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.cable.core.cable_bending_geometry import kernel as cable_bending_geometry
from neuron_sim.cable.core import cable_node_force
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class CableAddedMass(NamedTuple):
    added_mass: np.ndarray
    acceleration: np.ndarray
    velocity: np.ndarray
    position: np.ndarray
    fluid_reaction: np.ndarray


BINDING = Binding('cable_added_mass', (
    'position', 'velocity', 'node_mass', 'node_force', 'fluid_acceleration',
    'fluid_density', 'area', 'immersion', 'dt', 'fixed', 'enabled',
), CableAddedMass._fields)
_CableData = make_data_class((*BINDING.reads, 'added_mass', 'acceleration', 'fluid_reaction'))


def _assemble(cx, starts, ends):
    position = cx.fields['position']
    added = cx.temp(position.shape[0], 9)
    cx.issue('fill', added, added, 0.)
    if not starts:
        return added
    tangent = _conv.gather_static(cx, position, ends)
    origin = _conv.gather_static(cx, position, starts)
    cx.issue('sub', tangent, tangent, origin)
    cx.release(origin)
    undo = cable_bending_geometry._rescale(cx, tangent)
    length, valid = cable_bending_geometry._normalize(cx, tangent, 0.)
    cx.issue('mul', length, length, undo)
    _math._release(cx, undo, valid)
    for name in ('fluid_density', 'area', 'immersion'):
        cx.issue('mul', length, length, cx.fields[name])
    cx.issue('scale', length, length, .5)
    weight = cx.select(cx.fields['enabled'], length, 0.)
    cx.release(length)
    blocks = cx.temp(len(starts), 9)
    one = cx.binary('fill', weight, 1.)
    for row in range(3):
        for col in range(row + 1):
            entry = blocks.cols(3 * row + col)
            cx.issue('mul', entry, tangent.cols(row), tangent.cols(col))
            if row == col:
                cx.issue('sub', entry, one, entry)
            else:
                cx.issue('neg', entry, entry)
            cx.issue('mul', entry, entry, weight)
            if row != col:
                cx.issue('copy', blocks.cols(3 * col + row), entry)
    _math._release(cx, one, tangent, weight)
    edges = tuple(zip(starts, ends, strict=True))
    for first, count, left, right in cable_node_force._runs(edges):
        for node in (max(left, right), min(left, right)):
            target = added.rows(node, count)
            cx.issue('add', target, target, blocks.rows(first, count))
    cx.release(blocks)
    return added


def _solve(cx, added, mass, rhs):
    """In-place right-looking Cholesky and substitutions across all node rows."""
    lower = cx.binary('copy', added)
    inverse = []
    for col in range(3):
        pivot = lower.cols(4 * col)
        cx.issue('add', pivot, pivot, mass)
    for col in range(3):
        scale = emit_rsqrt(cx, lower.cols(4 * col))
        inverse.append(scale)
        current = rhs.cols(col)
        cx.issue('mul', current, current, scale)
        for row in range(col + 1, 3):
            factor = lower.cols(3 * row + col)
            cx.issue('mul', factor, factor, scale)
            _math._subtract_product(cx, rhs.cols(row), factor, current)
            for inner in range(col + 1, row + 1):
                _math._subtract_product(cx, lower.cols(3 * row + inner), factor, lower.cols(3 * inner + col))
    for col in reversed(range(3)):
        current = rhs.cols(col)
        for row in range(col + 1, 3):
            _math._subtract_product(cx, current, lower.cols(3 * row + col), rhs.cols(row))
        cx.issue('mul', current, current, inverse[col])
    _math._release(cx, lower, *inverse)


def emit(cx, starts, ends):
    fields = cx.fields
    added = _assemble(cx, starts, ends)
    fields['added_mass'] = added
    flow, force, fixed = (fields[name] for name in ('fluid_acceleration', 'node_force', 'fixed'))
    free = cx.binary('lt', fixed, 1.)
    mass = cx.select(free, fields['node_mass'], 1.)
    acceleration = _math.emit_mat_vec(cx, added, flow)
    cx.issue('add', acceleration, acceleration, force)
    _solve(cx, added, mass, acceleration)
    trace = cx.binary('add', added.cols(0), added.cols(4))
    cx.issue('add', trace, trace, added.cols(8))
    dry = cx.binary('le', trace, 0.)
    cx.release(trace)
    inverse = emit_recip(cx, mass)
    cx.release(mass)
    zero = cx.binary('fill', free, 0.)
    for axis in range(3):
        direct = cx.binary('mul', force.cols(axis), inverse)
        cx.issue('copy_if', acceleration.cols(axis), direct, dry)
        cx.issue('copy_if', acceleration.cols(axis), zero, fixed)
        cx.release(direct)
    cx.release(inverse)
    fields['acceleration'] = acceleration
    relative = cx.binary('sub', acceleration, flow)
    fields['fluid_reaction'] = _math.emit_mat_vec(cx, added, relative)
    for axis in range(3):
        cx.issue('copy_if', fields['fluid_reaction'].cols(axis), zero, dry)
    _math._release(cx, relative, zero, dry)
    step = fields['dt']
    magnitude = cx.binary('mask_bits', step, 0x7fffffff)
    active = cx.select(magnitude, free, 0.)
    _math._release(cx, magnitude, free)
    direction = acceleration
    for name in ('velocity', 'position'):
        updated = _math.emit_scale_add(cx, fields[name], step, direction)
        direction = cx.binary('copy', fields[name])
        for axis in range(3):
            cx.issue('copy_if', direction.cols(axis), updated.cols(axis), active)
        cx.release(updated)
        fields[name] = direction
    cx.release(active)


def build(nnode, edges, G=1):
    """Specialize only connectivity, node count and physical batch width."""
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if any(not 0 <= node < nnode for node in edges.flat):
        raise ValueError('node index out of range')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = max(1, len(edges)) if name in ('fluid_density', 'area', 'immersion', 'enabled') else nnode
        width = 3 if name in ('position', 'velocity', 'node_force', 'fluid_acceleration') else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in ('fixed', 'enabled') else nl.float32)
    emit(cx, *edges.T.tolist())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(position, velocity, node_mass, node_force, fluid_acceleration, fluid_density, area, immersion,
               dt, fixed, enabled):
        inputs = (position, velocity, node_mass, node_force, fluid_acceleration, fluid_density, area, immersion,
                  dt, fixed, enabled)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 9 + (np.int32,) * 2)


def _pack(position, velocity, edges, node_mass, node_force, fluid_acceleration, fluid_density,
          area, immersion, dt, fixed=False, enabled=True):
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    if velocity.shape != position.shape or velocity.dtype != position.dtype:
        raise ValueError('velocity must match position shape and dtype')
    nodes = position.shape[:2]
    segments = (nodes[0], len(edges))

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, np.float32), shape)

    fixed = np.broadcast_to(fixed, nodes)
    enabled = np.broadcast_to(enabled, segments)
    if fixed.dtype != np.bool_ or enabled.dtype != np.bool_:
        raise ValueError('fixed and enabled must be boolean masks')
    mass = field(node_mass, nodes)
    if any(not isfinite(value) or value < 0 or (not locked and value == 0)
           for value, locked in zip(mass.flat, fixed.flat, strict=True)):
        raise ValueError('expected finite nonnegative mass, positive on free nodes')
    fluid = [field(value, segments) for value in (fluid_density, area, immersion)]
    if any(not isfinite(value) or value < 0 for array in fluid for value in array.flat) or any(
            value > 1 for value in fluid[2].flat):
        raise ValueError('expected finite nonnegative fluid parameters and immersion <= 1')
    if not len(edges):
        fluid = [np.zeros((nodes[0], 1), np.float32)] * 3
        enabled = np.zeros((nodes[0], 1), bool)
    return _CableData(nodes[0], position.dtype, position, velocity, mass, field(node_force, position.shape),
                      field(fluid_acceleration, position.shape), *fluid, field(dt, nodes), fixed, enabled,
                      np.empty((*position.shape, 3), np.float32), np.empty_like(position), np.empty_like(position))


def run(position, velocity, edges, node_mass, node_force, fluid_acceleration, fluid_density,
        area, immersion, dt, fixed=False, enabled=True):
    data = _pack(position, velocity, edges, node_mass, node_force, fluid_acceleration, fluid_density,
                 area, immersion, dt, fixed, enabled)
    kernel = build(position.shape[1], edges)
    result = kernel.simulate(data) if position.size else data
    return CableAddedMass(*(getattr(result, name) for name in BINDING.writes))
