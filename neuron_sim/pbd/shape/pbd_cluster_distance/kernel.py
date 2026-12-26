"""Resident XPBD projections for ordered pairs of dynamic particle clusters."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('pbd_cluster_distance',
                  ('timestep', 'position', 'velocity', 'acceleration', 'mass', 'membership', 'fixed', 'valid',
                   'lower', 'upper', 'compliance'),
                  ('predicted_position', 'position', 'velocity', 'center', 'distance', 'gradient',
                   'effective_inv_mass', 'multiplier', 'reaction_impulse', 'solvable'))


def _reduce(cx, source, operation='sum_particles'):
    result = cx.temp(1, 1)
    cx.ops.append((operation, result.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1
    return result


def execute_ops(slots, ops):
    for instruction in ops:
        op, dst, src, _ = instruction
        if op in ('sum_particles', 'min_particles'):
            nisa.tensor_reduce(dst=conv._view(slots, dst), data=conv._view(slots, src), axis=(2, 3),
                               op=nl.add if op == 'sum_particles' else nl.min, engine=nisa.vector_engine)
        else:
            conv.execute_ops(slots, (instruction,))


def _weights(cx, index, mass, zero):
    particles = mass.shape[0]
    clusters = []
    for side in range(2):
        mask = cx.fields['membership'].rows((2 * index + side) * particles, particles)
        weight = cx.select(mask, mass, 0.)
        total = _reduce(cx, weight)
        present = cx.binary('greater', total, zero)
        inverse = emit_recip_or(cx, total, present, 0.)
        cx.release(total)
        fraction = cx.binary('mul_rows', weight, inverse)
        clusters.append((weight, present, inverse, fraction))
    coefficient = cx.binary('sub', clusters[1][3], clusters[0][3])
    for cluster in clusters:
        cx.release(cluster[3])
    return [cluster[:3] for cluster in clusters], coefficient


def _center(cx, position, cluster, center, ones):
    weight, present, inverse = cluster
    for axis in range(3):
        coordinate = position.cols(axis)
        masked = cx.select(weight, coordinate, float('inf'))
        minimum = _reduce(cx, masked, 'min_particles')
        cx.release(masked)
        origin = cx.select(present, minimum, 0.)
        cx.release(minimum)
        local = cx.binary('mul_rows', ones, origin)
        cx.issue('sub', local, coordinate, local)
        cx.issue('mul', local, local, weight)
        moment = _reduce(cx, local)
        cx.release(local)
        cx.issue('mul', moment, moment, inverse)
        cx.issue('add', center.cols(axis), origin, moment)
        cx.release(moment)
        cx.release(origin)


def _geometry(cx, index, pair, mobility, ones, zero):
    fields = cx.fields
    particles = mobility.shape[0]
    clusters, coefficient = pair
    centers = fields['center'].rows(2 * index, 2)
    for side, cluster in enumerate(clusters):
        _center(cx, fields['position'], cluster, centers.rows(side, 1), ones)
    normal = cx.binary('sub', centers.rows(1, 1), centers.rows(0, 1))
    complete = cx.binary('mul', clusters[0][1], clusters[1][1])
    for axis in range(3):
        cx.issue('mul', normal.cols(axis), normal.cols(axis), complete)
    cx.release(complete)
    length = _normalize(cx, normal)
    distance = fields['distance'].rows(index, 1)
    cx.issue('copy', distance, length)
    cx.release(length)
    gradient = fields['gradient'].rows(index * particles, particles)
    for axis in range(3):
        cx.issue('mul_rows', gradient.cols(axis), coefficient, normal.cols(axis))
    cx.release(normal)
    squares = cx.binary('mul', gradient, gradient)
    response = cx.temp(particles, 1)
    cx.issue('sum_cols', response, squares)
    cx.release(squares)
    cx.issue('mul', response, response, mobility)
    effective = _reduce(cx, response)
    cx.release(response)
    cx.issue('copy', fields['effective_inv_mass'].rows(index, 1), effective)
    active = cx.binary('greater', effective, zero)
    cx.issue('copy', fields['solvable'].rows(index, 1), active)
    return distance, gradient, effective, active


def _project(cx, index, geometry, alpha, mobility, dynamic, support):
    fields = cx.fields
    distance, gradient, effective, active = geometry
    previous = fields['multiplier'].rows(index, 1)
    trial = cx.binary('mul', effective, previous)
    cx.issue('sub', trial, distance, trial)
    lower, upper = (fields[name].rows(index, 1) for name in ('lower', 'upper'))
    below = cx.binary('greater', lower, trial)
    above = cx.binary('greater', trial, upper)
    target = cx.select(below, lower, trial)
    cx.issue('copy_if', target, upper, above)
    cx.release(below)
    cx.release(above)
    cx.issue('sub', target, target, trial)
    cx.release(trial)
    denominator = cx.binary('add', effective, alpha.rows(index, 1))
    inverse = emit_recip_or(cx, denominator, active, 0.)
    cx.release(denominator)
    cx.issue('mul', target, target, inverse)
    cx.release(inverse)
    updated = cx.select(active, target, previous)
    cx.release(target)
    change = cx.binary('sub', updated, previous)
    cx.issue('copy', previous, updated)
    cx.release(updated)
    for axis in range(3):
        impulse = cx.binary('mul_rows', gradient.cols(axis), change)
        reaction = fields['reaction_impulse'].cols(axis)
        work = cx.binary('add', reaction, impulse)
        cx.issue('copy_if', reaction, work, support)
        position = fields['position'].cols(axis)
        cx.issue('mul', work, impulse, mobility)
        cx.issue('add', work, position, work)
        cx.issue('copy_if', position, work, dynamic)
        cx.release(work)
        cx.release(impulse)
    cx.release(change)


def emit(cx, model, constants):
    particles, count, iterations = model
    fields = cx.fields
    dt = fields['timestep']
    inverse_dt = emit_recip(cx, dt, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    squared = cx.binary('mul', dt, dt)
    inverse_squared = emit_recip(cx, squared)
    cx.release(squared)
    alpha = cx.binary('mul_rows', fields['compliance'], inverse_squared)
    cx.release(inverse_squared)
    valid = fields['valid']
    support = cx.temp(particles, 1, nl.int32)
    dynamic = cx.temp(particles, 1, nl.int32)
    cx.issue('fill', support, support, 0)
    cx.issue('copy_if', support, valid, fields['fixed'])
    cx.issue('sub', dynamic, valid, support)
    mass = cx.select(valid, fields['mass'], 0.)
    mobility = emit_recip_or(cx, mass, dynamic, 0.)
    zero = cx.binary('fill', dt, 0.)
    ones = cx.binary('fill', mass, 1.)
    original = cx.binary('copy', fields['position'])
    predicted = fields['predicted_position']
    for axis in range(3):
        work = cx.binary('mul_rows', fields['acceleration'].cols(axis), dt)
        cx.issue('add', work, fields['velocity'].cols(axis), work)
        cx.issue('mul_rows', work, work, dt)
        cx.issue('add', work, original.cols(axis), work)
        target = predicted.cols(axis)
        cx.issue('fill', target, target, 0.)
        cx.issue('copy_if', target, original.cols(axis), support)
        cx.issue('copy_if', target, work, dynamic)
        cx.release(work)
    cx.issue('copy', fields['position'], predicted)
    for name in ('multiplier', 'reaction_impulse', 'velocity'):
        cx.issue('fill', fields[name], fields[name], 0.)
    pairs = [_weights(cx, index, mass, zero) for index in range(count)]
    cx.release(mass)
    for step in range(iterations + 1):
        for index, pair in enumerate(pairs):
            geometry = _geometry(cx, index, pair, mobility, ones, zero)
            if step < iterations:
                _project(cx, index, geometry, alpha, mobility, dynamic, support)
            cx.release(geometry[2])
            cx.release(geometry[3])
    for clusters, coefficient in pairs:
        for cluster in clusters:
            for tile in cluster:
                cx.release(tile)
        cx.release(coefficient)
    for axis in range(3):
        speed = cx.binary('sub', fields['position'].cols(axis), original.cols(axis))
        cx.issue('mul_rows', speed, speed, inverse_dt)
        cx.issue('copy_if', fields['velocity'].cols(axis), speed, dynamic)
        cx.release(speed)
        reaction = fields['reaction_impulse'].cols(axis)
        cx.issue('mul_rows', reaction, reaction, inverse_dt)
    for tile in (original, inverse_dt, alpha, support, dynamic, mobility, zero, ones):
        cx.release(tile)


def build(m, G=1):
    """Static model: (particle count, constraint count, projection rounds)."""
    particles, count, iterations = m
    if any(type(value) is not int for value in m) or min(particles, count) < 1 or iterations < 0:
        raise ValueError('expected positive particle/pair counts and nonnegative rounds')
    cx = conv.Context(G)
    tails = {'timestep': (1, 1), 'mass': (particles, 1), 'membership': (2 * count * particles, 1),
             'valid': (particles, 1), 'fixed': (particles, 1), 'center': (2 * count, 3),
             'gradient': (count * particles, 3)}
    for name in ('position', 'velocity', 'acceleration', 'predicted_position', 'reaction_impulse'):
        tails[name] = (particles, 3)
    masks = ('membership', 'valid', 'fixed', 'solvable')
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        cx.fields[name] = cx.temp(*tails.get(name, (count, 1)), nl.int32 if name in masks else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def cluster_kernel(timestep, position, velocity, acceleration, mass, membership, fixed, valid,
                       lower, upper, compliance):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, mass, membership, fixed, valid,
                                       lower, upper, compliance)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name in masks else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       cluster_kernel, shapes[:inputs], types)
