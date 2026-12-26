"""Ordered compliant projection between samples of two reference polylines."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_predict import kernel as pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('pbd_curve_stitch',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid',
                   'reference_position', 'coordinate', 'compliance', 'constraint_valid'),
                  ('predicted_position', 'position', 'velocity', 'endpoints', 'weights', 'anchor',
                   'response', 'multiplier', 'no_response'))


def _xyz(cx, scalar):
    vector = cx.temp(scalar.shape[0], 3)
    for axis in range(3):
        cx.issue('copy', vector.cols(axis), scalar)
    return vector


def _arc(cx, curve):
    points = conv.gather_static(cx, cx.fields['reference_position'], curve)
    count = len(curve) - 1
    delta = cx.binary('sub', points.rows(1, count), points.rows(0, count))
    cx.release(points)
    cx.issue('mul', delta, delta, delta)
    squared = cx.binary('add', delta.cols(0), delta.cols(1))
    cx.issue('add', squared, squared, delta.cols(2))
    cx.release(delta)
    zero = cx.binary('le', squared, 0.)
    safe = cx.binary('fill', squared, 1.)
    cx.issue('copy_if', squared, safe, zero)
    cx.release(safe)
    length = emit_rsqrt(cx, squared)
    cx.issue('mul', length, length, squared)
    cx.release(squared)
    arc = cx.temp(count + 1, 1)
    cx.issue('fill', arc, arc, 0.)
    cx.issue('copy_if', length, arc.rows(0, count), zero)
    cx.release(zero)
    for index in range(count):
        cx.issue('add', arc.rows(index + 1, 1), arc.rows(index, 1), length.rows(index, 1))
    cx.release(length)
    return arc


def _reciprocal_seed(cx, value):
    return cx.binary('recip_exact', value)


def _sample(cx, curve, coordinate, endpoints, weights, active):
    arc = _arc(cx, curve)
    distance = cx.binary('mul_rows', coordinate, arc.rows(len(curve) - 1, 1))
    ones = cx.binary('fill', coordinate, 1.)
    start = cx.binary('fill', coordinate, 0.)
    span = cx.binary('fill', coordinate, 0.)
    cx.issue('fill', endpoints, endpoints, 0.)
    bound = cx.binary('mul_rows', ones, arc.rows(len(curve) - 1, 1))
    for index in reversed(range(len(curve) - 1)):
        lower = cx.binary('mul_rows', ones, arc.rows(index, 1))
        positive = cx.binary('greater', bound, lower)
        beyond = cx.binary('greater', distance, bound)
        cx.issue('sub', beyond, ones, beyond)
        cx.issue('mul', positive, positive, beyond)
        cx.issue('sub', bound, bound, lower)
        cx.issue('copy_if', start, lower, positive)
        cx.issue('copy_if', span, bound, positive)
        for end in range(2):
            cx.issue('fill', beyond, beyond, float(curve[index + end]))
            cx.issue('copy_if', endpoints.cols(end), beyond, positive)
        cx.release(positive)
        cx.release(beyond)
        cx.release(bound)
        bound = lower
    cx.release(arc)
    usable = cx.binary('greater', span, bound)
    cx.release(bound)
    cx.issue('mul', active, active, usable)
    safe = cx.select(usable, span, 1.)
    cx.release(usable)
    cx.release(span)
    cx.issue('sub', distance, distance, start)
    cx.release(start)
    fraction = emit_div(cx, distance, safe, seed=_reciprocal_seed, steps=0)
    interior = cx.binary('greater', safe, distance)
    cx.issue('sub', interior, ones, interior)
    cx.issue('copy_if', fraction, ones, interior)
    cx.release(interior)
    cx.release(distance)
    cx.release(safe)
    cx.issue('sub', weights.cols(0), ones, fraction)
    cx.issue('copy', weights.cols(1), fraction)
    cx.release(fraction)
    cx.release(ones)


def _pair(cx, curves, reverse):
    fields = cx.fields
    coordinate = cx.select(fields['constraint_valid'], fields['coordinate'], 0.)
    ones = cx.binary('fill', coordinate, 1.)
    active = cx.select(fields['constraint_valid'], ones, 0.)
    endpoints = cx.temp(coordinate.shape[0], 4)
    weights = fields['weights']
    for side, curve in enumerate(curves):
        if side and reverse:
            cx.issue('sub', coordinate, ones, coordinate)
        _sample(cx, curve, coordinate, endpoints.cols(2 * side, 2), weights.cols(2 * side, 2), active)
    cx.release(coordinate)
    valid = cx.binary('copy', fields['valid'])
    coefficients = {}
    for node in dict.fromkeys((*curves[0], *curves[1])):
        invalid = cx.binary('mul_rows', ones, valid.rows(node, 1))
        cx.issue('sub', invalid, ones, invalid)
        sides = [cx.binary('fill', ones, 0.) for _ in curves]
        for slot in range(4):
            if node not in curves[slot // 2]:
                continue
            match = cx.binary('offset', endpoints.cols(slot), -float(node))
            cx.issue('abs', match, match)
            cx.issue('lt', match, match, 0.5)
            reject = cx.binary('mul', match, invalid)
            cx.issue('sub', reject, ones, reject)
            cx.issue('mul', active, active, reject)
            cx.release(reject)
            cx.issue('mul', match, match, weights.cols(slot))
            side = sides[slot // 2]
            cx.issue('add', side, side, match)
            cx.release(match)
        cx.release(invalid)
        coefficients[node] = sides
    cx.release(valid)
    cx.release(ones)
    for slot in range(4):
        cx.issue('mul', weights.cols(slot), weights.cols(slot), active)
        cx.issue('mul', endpoints.cols(slot), endpoints.cols(slot), active)
    cx.issue('copy', fields['endpoints'], endpoints)
    cx.release(endpoints)
    for sides in coefficients.values():
        for side in sides:
            cx.issue('mul', side, side, active)
    cx.release(active)
    return coefficients


def _project(cx, coefficients, iterations):
    fields = cx.fields
    response, multiplier = fields['response'], fields['multiplier']
    position = fields['position']
    cx.issue('fill', response, response, 0.)
    cx.issue('fill', multiplier, multiplier, 0.)
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    terms = []
    for node, (first, second) in coefficients.items():
        gradient = cx.binary('sub', first, second)
        mobility = cx.binary('mul_rows', gradient, mass.rows(node, 1))
        term = cx.binary('mul', mobility, gradient)
        cx.issue('add', response, response, term)
        cx.release(term)
        terms.append((position.rows(node, 1), _xyz(cx, gradient), _xyz(cx, mobility)))
        cx.release(gradient)
        cx.release(mobility)
    cx.release(mass)
    disabled = cx.binary('le', response, 0.)
    cx.issue('copy', fields['no_response'], disabled)
    step = fields['timestep']
    squared = cx.binary('mul', step, step)
    inverse = emit_recip(cx, squared)
    cx.release(squared)
    alpha = cx.binary('mul_rows', fields['compliance'], inverse)
    cx.release(inverse)
    fallback = cx.binary('fill', alpha, 0.)
    cx.issue('copy_if', alpha, fallback, disabled)
    divisor = cx.binary('add', response, alpha)
    cx.issue('fill', fallback, fallback, 1.)
    cx.issue('copy_if', divisor, fallback, disabled)
    scale = emit_recip(cx, divisor)
    cx.issue('fill', fallback, fallback, 0.)
    cx.issue('copy_if', scale, fallback, disabled)
    cx.release(fallback)
    cx.release(disabled)
    cx.release(divisor)
    softness, factor = _xyz(cx, alpha), _xyz(cx, scale)
    cx.release(alpha)
    cx.release(scale)
    change, work = cx.temp(1, 3), cx.temp(1, 3)
    for _ in range(iterations):
        for row in range(response.shape[0]):
            current = multiplier.rows(row, 1)
            cx.issue('fill', change, change, 0.)
            for point, gradient, _mobility in terms:
                cx.issue('mul', work, point, gradient.rows(row, 1))
                cx.issue('add', change, change, work)
            cx.issue('mul', work, current, softness.rows(row, 1))
            cx.issue('add', change, change, work)
            cx.issue('mul', change, change, factor.rows(row, 1))
            cx.issue('sub', current, current, change)
            for point, _gradient, mobility in terms:
                cx.issue('mul', work, change, mobility.rows(row, 1))
                cx.issue('sub', point, point, work)
    for tile in (change, work, softness, factor):
        cx.release(tile)
    for _, gradient, mobility in terms:
        cx.release(gradient)
        cx.release(mobility)
    anchor = fields['anchor']
    cx.issue('fill', anchor, anchor, 0.)
    for node, sides in coefficients.items():
        for side, weight in enumerate(sides):
            part = _xyz(cx, weight)
            cx.release(weight)
            cx.issue('mul_rows', part, part, position.rows(node, 1))
            target = anchor.cols(3 * side, 3)
            cx.issue('add', target, target, part)
            cx.release(part)


def emit(cx, model, constants):
    particles, count, first, second, iterations, reverse = model
    fields = cx.fields
    step = _xyz(cx, fields['timestep'])
    zero = cx.binary('fill', fields['inv_mass'], 0.)
    unit = cx.binary('greater', fields['inv_mass'], zero)
    cx.release(zero)
    gravity = cx.binary('fill', step, 0.)
    original, speed = cx.temp(particles, 3), cx.temp(particles, 3)
    dynamic, fixed = (cx.temp(particles, 1, nl.int32) for _ in range(2))
    cx.fields = dict(fields, timestep=step, force=fields['acceleration'], inv_mass=unit, gravity=gravity,
                     original_position=original, predicted_velocity=speed, dynamic=dynamic, fixed=fixed)
    pbd_predict.emit(cx, particles, ())
    for tile in (unit, gravity, speed, dynamic):
        cx.release(tile)
    cx.fields = fields
    cx.issue('copy', fields['position'], fields['predicted_position'])
    if count:
        _project(cx, _pair(cx, (first, second), reverse), iterations)
        for axis in range(3):
            cx.issue('copy_if', fields['position'].cols(axis), original.cols(axis), fixed)
    cx.release(fixed)
    cx.fields = dict(fields, timestep=step, original_position=original, projected_position=fields['position'])
    pbd_velocity_recovery.emit(cx, particles, ())
    cx.fields = fields
    cx.release(original)
    cx.release(step)


def build(m, G=1):
    """Static model: (nparticle, nstitch, curve_a, curve_b, iterations, reverse)."""
    particles, count, first, second, iterations, reverse = m
    for value in (particles, count, iterations):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 0:
            raise ValueError('expected nonnegative integer sizes and iteration count')
    if not isinstance(reverse, (bool, np.bool_)):
        raise TypeError('expected boolean reverse')
    curves = []
    for curve in (first, second):
        nodes = np.asarray(curve)
        if nodes.ndim != 1 or nodes.size < 2 or nodes.dtype.kind not in 'iu':
            raise ValueError('expected ordered integer node indices')
        if any(not 0 <= int(node) < particles for node in nodes):
            raise ValueError('curve node out of range')
        curves.append(tuple(map(int, nodes)))
    cx = conv.Context(G)
    reads = BINDING.reads if count else BINDING.reads[:6]
    writes = BINDING.writes if count else BINDING.writes[:3]
    widths = dict(position=3, velocity=3, acceleration=3, predicted_position=3, reference_position=3,
                  endpoints=4, weights=4, anchor=6, multiplier=3)
    integers = ('valid', 'constraint_valid', 'endpoints', 'no_response')
    for name in dict.fromkeys(reads + writes):
        rows = count if name in BINDING.reads[7:] + BINDING.writes[3:] else particles
        cx.fields[name] = cx.temp(1 if name == 'timestep' else rows, widths.get(name, 1),
                                  nl.int32 if name in integers else nl.float32)
    emit(cx, (particles, count, *curves, iterations, reverse), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    inputs = len(reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def stitch(timestep, position, velocity, acceleration, inv_mass, valid, reference_position=None,
               coordinate=None, compliance=None, constraint_valid=None):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (timestep, position, velocity, acceleration, inv_mass, valid, reference_position,
                coordinate, compliance, constraint_valid)
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        if count:
            return (result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7], result[8])
        return result[0], result[1], result[2]

    types = tuple(np.int32 if name in integers else np.float32 for name in reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       stitch, shapes[:inputs], types, input_names=reads, output_names=writes)
