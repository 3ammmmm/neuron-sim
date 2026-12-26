"""Ordered unilateral cable projections with resident node and multiplier state."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding, make_data_class


class CableTensionLimit(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    tension: np.ndarray
    reaction: np.ndarray


BINDING = Binding('cable_tension_limit',
                  ('initial_position', 'initial_velocity', 'inv_mass', 'max_length', 'external_force', 'dt'),
                  CableTensionLimit._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes)


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _geometry(cx, delta):
    """Match hypot's infinite norm and divide-where-positive for nonfinite rows."""
    magnitude = cx.binary('abs', delta)
    infinite = cx.binary('ge', magnitude, float('inf'))
    cx.release(magnitude)
    count = cx.temp(1, 1)
    cx.issue('sum_cols', count, infinite)
    cx.release(infinite)
    direction = cx.binary('copy', delta)
    length, valid = _unit_and_length(cx, direction)
    cx.release(valid)
    infinity = cx.binary('fill', length, float('inf'))
    cx.issue('copy_if', length, infinity, count)
    cx.release(infinity)
    defined = cx.binary('ge', length, 0.)
    cx.issue('scale', delta, delta, 0.)
    for col in range(3):
        component = direction.cols(col)
        cx.issue('copy_if', component, delta.cols(col), count)
        cx.issue('fill', delta.cols(col), delta.cols(col), 0.)
        cx.issue('copy_if', delta.cols(col), component, defined)
    for tile in (count, defined, direction):
        cx.release(tile)
    return length


def _project(cx, edge, start, end, inverse, movable):
    fields = cx.fields
    position, load = fields['position'], fields['reaction']
    direction = cx.binary('sub', position.rows(end, 1), position.rows(start, 1))
    change = _geometry(cx, direction)
    cx.issue('sub', change, change, fields['max_length'].rows(edge, 1))
    difference = cx.select(movable, change, 0.)
    cx.issue('mul', change, difference, inverse)
    cx.release(difference)
    previous = fields['tension'].rows(edge, 1)
    updated = cx.binary('add', previous, change)
    negative = cx.binary('lt', updated, 0.)
    cx.issue('fill', change, change, 0.)
    cx.issue('copy_if', updated, change, negative)
    cx.release(negative)
    cx.issue('sub', change, updated, previous)
    cx.issue('copy', previous, updated)
    cx.release(updated)
    for col in range(3):
        component = direction.cols(col)
        cx.issue('mul', component, component, change)
    cx.release(change)
    for node, op in ((start, 'add'), (end, 'sub')):
        support = load.rows(node, 1)
        cx.issue(op, support, support, direction)
        weight = fields['inv_mass'].rows(node, 1)
        for col in range(3):
            displacement = cx.binary('mul', direction.cols(col), weight)
            target = position.rows(node, 1).cols(col)
            cx.issue(op, target, target, displacement)
            cx.release(displacement)
    cx.release(direction)


def emit(cx, edges, iterations):
    fields = cx.fields
    initial, speed = fields['initial_position'], fields['initial_velocity']
    weights, force, step = fields['inv_mass'], fields['external_force'], fields['dt']
    fixed = cx.binary('le', weights, 0.)
    predicted = cx.temp(*initial.shape)
    for col in range(3):
        target = predicted.cols(col)
        cx.issue('mul', target, force.cols(col), weights)
        cx.issue('mul_rows', target, target, step)
        cx.issue('add', target, speed.cols(col), target)
        cx.issue('mul_rows', target, target, step)
        cx.issue('add', target, initial.cols(col), target)
        cx.issue('copy_if', target, initial.cols(col), fixed)
    position = cx.binary('copy', predicted)
    load = cx.binary('fill', initial, 0.)
    multiplier = cx.binary('fill', fields['max_length'], 0.)
    fields.update(predicted_position=predicted, position=position, reaction=load, tension=multiplier)
    if iterations and edges:
        totals = cx.temp(len(edges), 1)
        for edge, (start, end) in enumerate(edges):
            cx.issue('add', totals.rows(edge, 1), weights.rows(start, 1), weights.rows(end, 1))
        movable = cx.binary('greater', totals, multiplier)
        inverse = emit_recip_or(cx, totals, movable, 0., seed=_exact, steps=0)
        cx.release(totals)
        for _ in range(iterations):
            for edge, (start, end) in enumerate(edges):
                _project(cx, edge, start, end, inverse.rows(edge, 1), movable.rows(edge, 1))
        cx.release(inverse)
        cx.release(movable)

    dt_squared = cx.binary('mul', step, step)
    force_scale = emit_recip(cx, dt_squared, seed=_exact, steps=0)
    cx.release(dt_squared)
    speed_scale = emit_recip(cx, step, seed=_exact, steps=0)
    cx.issue('mul_rows', multiplier, multiplier, force_scale)
    velocity = cx.binary('sub', position, initial)
    zero = cx.binary('fill', weights, 0.)
    for col in range(3):
        component = velocity.cols(col)
        cx.issue('mul_rows', component, component, speed_scale)
        cx.issue('copy_if', component, zero, fixed)
        support = load.cols(col)
        cx.issue('mul_rows', support, support, force_scale)
        value = cx.binary('neg', force.cols(col))
        cx.issue('sub', value, value, support)
        cx.issue('fill', support, support, 0.)
        cx.issue('copy_if', support, value, fixed)
        cx.release(value)
    fields['velocity'] = velocity
    for tile in (zero, fixed, speed_scale, force_scale):
        cx.release(tile)


def build(nnode, edges, iterations, G=1):
    """Specialize connectivity and sweep count; an empty edge list uses one padding row."""
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer (nedge, 2) edges')
    if nnode < 0 or any(not 0 <= node < nnode for node in edges.flat):
        raise ValueError('node index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = _conv.Context(G)
    sizes = ((nnode, 3), (nnode, 3), (nnode, 1), (max(1, len(edges)), 1), (nnode, 3), (1, 1))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size)
    emit(cx, edges.tolist(), int(iterations))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(sizes) + len(outputs)

    @nki.jit
    def kernel(initial_position, initial_velocity, inv_mass, max_length, external_force, dt):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((initial_position, initial_velocity, inv_mass, max_length, external_force, dt)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(sizes)])


def prepare(position, velocity, inv_mass, edges, max_length, external_force, dt, iterations):
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (nenv, nnode, 3) states')
    if position.dtype != np.float32 or velocity.dtype != position.dtype:
        raise ValueError('expected float32 states')
    nenv, nnode = position.shape[:2]
    kernel = build(nnode, edges, iterations)
    step = np.asarray(dt, dtype=np.float32)
    if step.ndim or not 0 < step < np.inf:
        raise ValueError('expected finite positive scalar dt')
    weights = np.broadcast_to(np.asarray(inv_mass, np.float32), (nenv, nnode))
    limits = np.broadcast_to(np.asarray(max_length, np.float32), (nenv, len(edges)))
    if any(not 0 <= value < np.inf for field in (weights, limits) for value in field.flat):
        raise ValueError('expected finite nonnegative inverse masses and length limits')
    if not len(edges):
        limits = np.zeros((nenv, 1), np.float32)
    force = np.broadcast_to(np.asarray(external_force, np.float32), position.shape)
    data = _CableData(nenv, position.dtype, position, velocity, weights, limits, force, np.broadcast_to(step, (nenv,)),
                      np.empty_like(position), np.empty_like(position), np.empty_like(position),
                      np.empty_like(limits), np.empty_like(position))
    return kernel, data


def run(position, velocity, inv_mass, edges, max_length, external_force, dt, iterations):
    kernel, data = prepare(position, velocity, inv_mass, edges, max_length, external_force, dt, iterations)
    result = kernel.simulate(data) if position.size else data
    return CableTensionLimit(result.predicted_position, result.position, result.velocity,
                             result.tension[:, :len(edges)], result.reaction)
