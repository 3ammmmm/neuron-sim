"""Runtime edge/face ties with ordered, resident PBD updates."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_predict import kernel as pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.primitives.vector_math.kernel import _release, _scale
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('pbd_hanging_nodes',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid',
                   'rest_position', 'weights', 'bindings', 'constraint_valid'),
                  ('predicted_position', 'projected_position', 'recovered_velocity', 'reaction',
                   'correction', 'multiplier', 'active', 'no_response'))


def _predict(cx, particles):
    fields = cx.fields
    zero = cx.binary('fill', fields['inv_mass'], 0.)
    unit = cx.binary('greater', fields['inv_mass'], zero)
    cx.release(zero)
    gravity = cx.binary('fill', fields['timestep'], 0.)
    scratch = dict(original_position=cx.temp(particles, 3), predicted_velocity=cx.temp(particles, 3),
                   dynamic=cx.temp(particles, 1, nl.int32), fixed=cx.temp(particles, 1, nl.int32))
    cx.fields = dict(fields, **scratch, inv_mass=unit, force=fields['acceleration'], gravity=gravity)
    pbd_predict.emit(cx, particles, ())
    cx.fields = fields
    _release(cx, unit, gravity, *scratch.values())
    cx.issue('copy', fields['projected_position'], fields['predicted_position'])


def _equal(cx, indices, index):
    match = cx.binary('ge', indices, index)
    upper = cx.binary('le', indices, index)
    cx.issue('mul', match, match, upper)
    cx.release(upper)
    return match


def _weights(cx, width):
    fields = cx.fields
    weights = fields['weights']
    count = weights.shape[0]
    low = cx.binary('ge', weights, 0.)
    high = cx.binary('le', weights, 1.)
    cx.issue('mul', low, low, high)
    usable = cx.temp(count, 1)
    cx.issue('min_cols', usable, low)
    clean = cx.select(low, weights, 0.)
    _release(cx, low, high)
    total = cx.binary('add', clean.cols(0), clean.cols(1))
    eps = float(np.finfo(np.float32).eps)
    required = cx.binary('fill', total, float(width))
    if width == 4:
        last = clean.cols(2)
        cx.issue('add', total, total, last)
        edge = _equal(cx, fields['bindings'].cols(3), -1)
        cx.issue('sub', required, required, edge)
        empty = cx.binary('le', last, 0.)
        full = cx.binary('fill', total, 1.)
        cx.issue('copy_if', full, empty, edge)
        cx.issue('mul', usable, usable, full)
        _release(cx, empty, full, edge)
    cx.issue('offset', total, total, -1.)
    error = cx.binary('abs', total)
    limit = cx.binary('offset', required, -1.)
    cx.issue('scale', limit, limit, eps)
    bad = cx.binary('greater', error, limit)
    cx.issue('fill', total, total, 0.)
    cx.issue('copy_if', usable, total, bad)
    enabled = cx.select(fields['constraint_valid'], usable, 0.)
    _release(cx, usable, total, error, limit, bad)
    return enabled, required, clean


def _address(cx, particles, width):
    fields = cx.fields
    enabled, required, weights = _weights(cx, width)
    count = enabled.shape[0]
    rest = fields['rest_position']
    magnitude = cx.binary('abs', rest)
    finite = cx.binary('lt', magnitude, float('inf'))
    valid = cx.temp(particles, 1)
    cx.issue('min_cols', valid, finite)
    _release(cx, magnitude, finite)
    present = cx.select(fields['valid'], valid, 0.)
    cx.release(valid)
    mass = cx.select(present, fields['inv_mass'], 0.)
    gradient = cx.temp(count, width)
    cx.issue('fill', gradient, gradient, 1.)
    cx.issue('neg', gradient.cols(1, width - 1), weights)
    cx.release(weights)
    found = cx.binary('fill', enabled, 0.)
    endpoint_mass = cx.binary('fill', gradient, 0.)
    rows = [cx.temp(particles, 1) for _ in range(count)]
    for node in range(particles):
        matches = _equal(cx, fields['bindings'], node)
        hits = cx.temp(count, 1)
        cx.issue('sum_cols', hits, matches)
        unique = _equal(cx, hits, 1)
        cx.issue('mul_rows', unique, unique, present.rows(node, 1))
        cx.issue('add', found, found, unique)
        _release(cx, hits, unique)
        selected = cx.select(matches, gradient, 0.)
        column = cx.temp(count, 1)
        cx.issue('sum_cols', column, selected)
        for row, coefficients in enumerate(rows):
            cx.issue('copy', coefficients.rows(node, 1), column.rows(row, 1))
        _release(cx, selected, column)
        for end in range(width):
            term = cx.binary('mul_rows', matches.cols(end), mass.rows(node, 1))
            dest = endpoint_mass.cols(end)
            cx.issue('add', dest, dest, term)
            cx.release(term)
        cx.release(matches)
    missing = cx.binary('greater', required, found)
    cx.issue('fill', found, found, 0.)
    cx.issue('copy_if', enabled, found, missing)
    cx.issue('copy', fields['active'], enabled)
    _release(cx, present, found, required, missing)
    squares = cx.binary('mul', gradient, gradient)
    cx.issue('mul', squares, squares, endpoint_mass)
    response = cx.binary('copy', squares.cols(0))
    for end in range(1, width):
        cx.issue('add', response, response, squares.cols(end))
    cx.release(squares)
    zero = cx.binary('fill', response, 0.)
    positive = cx.binary('greater', response, zero)
    solve = cx.select(enabled, positive, 0.)
    cx.issue('le', fields['no_response'], solve, 0.)
    safe = cx.select(solve, response, 1.)
    inverse = emit_recip(cx, safe, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    _release(cx, safe, response, enabled, positive, zero)
    for row, coefficients in enumerate(rows):
        cx.issue('mul_rows', coefficients, coefficients, solve.rows(row, 1))
    return rows, mass, gradient, endpoint_mass, solve, inverse


def _commit(cx, coeff, mass, inverse, increment):
    points = cx.fields['projected_position']
    offset = cx.binary('sub', points, cx.fields['rest_position'])
    used = cx.binary('abs', coeff)
    selected = cx.binary('fill', offset, 0.)
    for axis in range(3):
        cx.issue('copy_if', selected.cols(axis), offset.cols(axis), used)
    cx.release(offset)
    terms = _scale(cx, coeff, selected)
    cx.release(selected)
    residual = cx.binary('copy', terms.rows(0, 1))
    for node in range(1, points.shape[0]):
        cx.issue('add', residual, residual, terms.rows(node, 1))
    cx.release(terms)
    cx.issue('neg', residual, residual)
    for axis in range(3):
        cx.issue('mul', increment.cols(axis), inverse, residual.cols(axis))
    cx.release(residual)
    impulse = cx.binary('fill', points, 1.)
    cx.issue('mul_rows', impulse, impulse, increment)
    reaction = _scale(cx, coeff, impulse)
    delta = _scale(cx, mass, reaction)
    _release(cx, impulse, reaction)
    cx.issue('add', delta, points, delta)
    fixed = cx.binary('le', mass, 0.)
    zero = cx.binary('fill', mass, 0.)
    cx.issue('copy_if', used, zero, fixed)
    for axis in range(3):
        cx.issue('copy_if', points.cols(axis), delta.cols(axis), used)
    _release(cx, delta, used, zero, fixed)


def _project(cx, particles, width, iterations):
    fields = cx.fields
    load = fields['multiplier']
    rows, mass, gradient, endpoint_mass, solve, inverse = _address(cx, particles, width)
    for name in ('multiplier', 'reaction', 'correction'):
        cx.issue('fill', fields[name], fields[name], 0.)
    increments = cx.temp(*load.shape)
    for end in range(width):
        clean = cx.select(solve, gradient.cols(end), 0.)
        cx.issue('copy', gradient.cols(end), clean)
        cx.release(clean)
    for _ in range(iterations):
        for row, coeff in enumerate(rows):
            _commit(cx, coeff, mass, inverse.rows(row, 1), increments.rows(row, 1))
        cx.issue('add', load, load, increments)
        for end in range(width):
            reaction = _scale(cx, gradient.cols(end), increments)
            correction = _scale(cx, endpoint_mass.cols(end), reaction)
            for name, value in (('reaction', reaction), ('correction', correction)):
                dest = fields[name].cols(3 * end, 3)
                cx.issue('add', dest, dest, value)
            _release(cx, reaction, correction)
    _release(cx, *rows, mass, inverse, gradient, endpoint_mass, solve, increments)


def emit(cx, model, constants):
    particles, count, width, iterations = model
    fields = cx.fields
    _predict(cx, particles)
    if count:
        _project(cx, particles, width, iterations)
    cx.fields = dict(fields, original_position=fields['position'], velocity=fields['recovered_velocity'])
    pbd_velocity_recovery.emit(cx, particles, constants)
    cx.fields = fields


def build(nparticle, count, width, iterations, G=1):
    """Specialize dimensions only. Supply bindings as int32 [E,C,K] at launch."""
    model = nparticle, count, width, iterations
    if any(not isinstance(size, (int, np.integer)) or isinstance(size, bool) for size in model):
        raise ValueError('expected integer dimensions and iterations')
    if nparticle <= 0 or count < 0 or width not in (3, 4) or iterations < 0:
        raise ValueError('invalid particle count, relation shape or iterations')
    cx = conv.Context(G)
    reads = BINDING.reads if count else BINDING.reads[:6]
    writes = BINDING.writes if count else BINDING.writes[:3]
    bits = ('valid', 'constraint_valid', 'active', 'no_response')
    widths = dict(inv_mass=1, bindings=width, weights=width - 1, reaction=3 * width, correction=3 * width)
    types = tuple(np.int32 if name in (*bits, 'bindings') else np.float32 for name in reads)
    for name in (*reads, *writes):
        rows = count if name in BINDING.reads[7:] + BINDING.writes[3:] else nparticle
        cx.fields[name] = cx.temp(1 if name == 'timestep' else rows, 1 if name in bits else widths.get(name, 3),
                                  nl.int32 if name in (*bits, 'bindings') else nl.float32)
    emit(cx, model, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(reads) + len(writes)

    @nki.jit
    def kernel(timestep, position, velocity, acceleration, inv_mass, valid, rest_position=None,
               weights=None, bindings=None, constraint_valid=None):
        inputs = (timestep, position, velocity, acceleration, inv_mass, valid, rest_position,
                  weights, bindings, constraint_valid)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(reads)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(reads)], types, reads, writes)
