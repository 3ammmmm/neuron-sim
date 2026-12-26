"""Resident, ordered PBD projections of mass-weighted squared radii."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('pbd_cluster_gyration',
                  ('position', 'velocity', 'acceleration', 'mass', 'fixed', 'valid', 'lower', 'upper', 'compliance'),
                  ('predicted_position', 'position', 'velocity', 'center', 'radius_squared', 'gradient',
                   'multiplier', 'reaction_impulse'))


def _xyz(cx, scalar):
    vector = cx.temp(scalar.shape[0], 3)
    for axis in range(3):
        cx.issue('copy', vector.cols(axis), scalar)
    return vector


def _masked(cx, mask, vector, default=0.):
    result = cx.binary('fill', vector, default)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _weights(cx, nodes, mass):
    total = cx.temp(1, 1)
    cx.issue('fill', total, total, 0.)
    for node in nodes:
        cx.issue('add', total, total, mass.rows(node, 1))
    zero = cx.binary('fill', total, 0.)
    present = cx.binary('greater', total, zero)
    cx.release(zero)
    inverse = emit_recip_or(cx, total, present, 0.)
    cx.release(total)
    fractions = [cx.binary('mul', mass.rows(node, 1), inverse) for node in nodes]
    return present, inverse, fractions


def _moments(cx, cluster, nodes, mass, present, inverse, fractions):
    fields = cx.fields
    position = fields['position']
    center = fields['center'].rows(cluster, 1)
    radius = fields['radius_squared'].rows(cluster, 1)
    gradient = fields['gradient'].rows(cluster * position.shape[0], position.shape[0])
    cx.issue('fill', gradient, gradient, 0.)
    cx.issue('fill', radius, radius, 0.)
    cx.issue('fill', center, center, float(np.finfo(np.float32).max))
    for node in nodes:
        candidate = _masked(cx, fields['valid'].rows(node, 1), position.rows(node, 1), float(np.finfo(np.float32).max))
        smaller = cx.binary('greater', center, candidate)
        cx.issue('copy_if', center, candidate, smaller)
        cx.release(smaller)
        cx.release(candidate)
    origin = _masked(cx, present, center)
    cx.issue('fill', center, center, 0.)
    for node in nodes:
        local = gradient.rows(node, 1)
        difference = cx.binary('sub', position.rows(node, 1), origin)
        for axis in range(3):
            cx.issue('copy_if', local.cols(axis), difference.cols(axis), fields['valid'].rows(node, 1))
        cx.release(difference)
        weight = _xyz(cx, mass.rows(node, 1))
        cx.issue('mul', weight, weight, local)
        cx.issue('add', center, center, weight)
        cx.release(weight)
    scale = _xyz(cx, inverse)
    cx.issue('mul', center, center, scale)
    cx.release(scale)
    for node, fraction in zip(nodes, fractions, strict=True):
        offset = gradient.rows(node, 1)
        centered = cx.binary('sub', offset, center)
        for axis in range(3):
            cx.issue('copy_if', offset.cols(axis), centered.cols(axis), fields['valid'].rows(node, 1))
        cx.release(centered)
        norm = emit_dot3(cx, offset, offset)
        cx.issue('mul', norm, norm, fraction)
        cx.issue('add', radius, radius, norm)
        cx.release(norm)
        factor = _xyz(cx, fraction)
        cx.issue('scale', factor, factor, 2.)
        cx.issue('mul', offset, offset, factor)
        cx.release(factor)
    cx.issue('add', center, origin, center)
    cx.release(origin)
    return radius, gradient


def _project(cx, cluster, nodes, radius, gradient, mobility, dynamic, alpha):
    fields = cx.fields
    previous = fields['multiplier'].rows(cluster, 1)
    lower = fields['lower'].rows(cluster, 1)
    upper = fields['upper'].rows(cluster, 1)
    effective = cx.binary('fill', radius, 0.)
    for node in nodes:
        direction = gradient.rows(node, 1)
        term = emit_dot3(cx, direction, direction)
        cx.issue('mul', term, term, mobility.rows(node, 1))
        cx.issue('add', effective, effective, term)
        cx.release(term)
    trial = cx.binary('mul', effective, previous)
    cx.issue('sub', trial, radius, trial)
    below = cx.binary('greater', lower, trial)
    above = cx.binary('greater', trial, upper)
    residual = cx.select(below, lower, trial)
    cx.issue('copy_if', residual, upper, above)
    cx.issue('sub', residual, residual, trial)
    for tile in (below, above, trial):
        cx.release(tile)
    zero = cx.binary('fill', effective, 0.)
    active = cx.binary('greater', effective, zero)
    cx.release(zero)
    cx.issue('add', effective, effective, alpha.rows(cluster, 1))
    safe = cx.select(active, effective, 1.)
    cx.release(effective)
    updated = emit_div(cx, residual, safe)
    cx.release(residual)
    cx.release(safe)
    delta = cx.binary('sub', updated, previous)
    cx.issue('copy_if', previous, updated, active)
    cx.release(updated)
    change = cx.select(active, delta, 0.)
    cx.release(delta)
    cx.release(active)
    step = _xyz(cx, change)
    cx.release(change)
    for node in nodes:
        correction = cx.binary('mul', step, gradient.rows(node, 1))
        reaction = fields['reaction_impulse'].rows(node, 1)
        support = _masked(cx, fields['fixed'].rows(node, 1), correction)
        cx.issue('add', reaction, reaction, support)
        cx.release(support)
        move = _xyz(cx, mobility.rows(node, 1))
        cx.issue('mul', move, move, correction)
        cx.release(correction)
        point = fields['position'].rows(node, 1)
        cx.issue('add', move, point, move)
        for axis in range(3):
            cx.issue('copy_if', point.cols(axis), move.cols(axis), dynamic.rows(node, 1))
        cx.release(move)
    cx.release(step)


def emit(cx, model, constants):
    nodes_by_cluster, dt, iterations = model
    fields = cx.fields
    valid, fixed = fields['valid'], fields['fixed']
    dynamic = cx.temp(*valid.shape, nl.int32)
    cx.issue('copy', dynamic, valid)
    zeros = cx.temp(*valid.shape, nl.int32)
    cx.issue('fill', zeros, zeros, 0)
    cx.issue('copy_if', dynamic, zeros, fixed)
    cx.release(zeros)
    mass = cx.select(valid, fields['mass'], 0.)
    mobility = emit_recip_or(cx, mass, dynamic, 0.)
    original = _masked(cx, valid, fields['position'])
    speed = _masked(cx, dynamic, fields['velocity'])
    work = _masked(cx, dynamic, fields['acceleration'])
    cx.issue('scale', work, work, dt)
    cx.issue('add', work, speed, work)
    cx.release(speed)
    cx.issue('scale', work, work, dt)
    cx.issue('add', work, original, work)
    predicted = fields['predicted_position']
    cx.issue('copy', predicted, original)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), work.cols(axis), dynamic)
    cx.release(work)
    cx.issue('copy', fields['position'], fields['predicted_position'])
    for name in ('multiplier', 'reaction_impulse'):
        cx.issue('fill', fields[name], fields[name], 0.)
    alpha = cx.binary('scale', fields['compliance'], float(np.float32(1) / np.float32(dt * dt)))
    weights = [_weights(cx, nodes, mass) for nodes in nodes_by_cluster]
    for sweep in range(iterations + 1):
        for cluster, nodes in enumerate(nodes_by_cluster):
            radius, gradient = _moments(cx, cluster, nodes, mass, *weights[cluster])
            if sweep < iterations:
                _project(cx, cluster, nodes, radius, gradient, mobility, dynamic, alpha)
    for present, inverse, fractions in weights:
        for tile in (present, inverse, *fractions):
            cx.release(tile)
    for tile in (mass, mobility, alpha):
        cx.release(tile)
    displacement = cx.binary('sub', fields['position'], original)
    cx.release(original)
    inverse_dt = float(np.float32(1) / np.float32(dt))
    cx.issue('scale', fields['velocity'], displacement, inverse_dt)
    cx.release(displacement)
    cx.release(dynamic)
    reaction = fields['reaction_impulse']
    cx.issue('scale', reaction, reaction, inverse_dt)


def build(m, G=1):
    """Static standalone model: membership, timestep and iterations attributes."""
    membership = np.asarray(m.membership)
    if membership.ndim != 2 or membership.dtype != np.bool_ or not all(membership.shape):
        raise ValueError('expected a nonempty boolean membership matrix')
    dt = float(np.float32(m.timestep))
    if not np.isfinite(dt) or dt <= 0 or isinstance(m.iterations, bool) or not isinstance(
            m.iterations, (int, np.integer)) or m.iterations < 0:
        raise ValueError('expected positive timestep and nonnegative integer iterations')
    clusters, particles = membership.shape
    nodes = [np.flatnonzero(row).tolist() for row in membership]
    cx = conv.Context(G)
    for name in dict.fromkeys((*BINDING.reads, *BINDING.writes)):
        per_cluster = name in ('center', 'radius_squared', 'lower', 'upper', 'compliance', 'multiplier')
        rows = clusters if per_cluster else particles
        if name == 'gradient':
            rows *= clusters
        width = 3 if name in ('position', 'velocity', 'acceleration', 'predicted_position', 'center',
                              'gradient', 'reaction_impulse') else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in ('fixed', 'valid') else nl.float32)
    emit(cx, (nodes, dt, int(m.iterations)), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def gyration(position, velocity, acceleration, mass, fixed, valid, lower, upper, compliance):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (position, velocity, acceleration, mass, fixed, valid, lower, upper, compliance)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7]

    input_types = tuple(np.int32 if name in ('fixed', 'valid') else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       gyration, shapes[:len(input_types)], input_types)
