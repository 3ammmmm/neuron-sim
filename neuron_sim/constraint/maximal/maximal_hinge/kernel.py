"""Five-row maximal-coordinate hinge, one independent pair per environment."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('maximal_hinge',
                  ('xpos', 'xquat', 'local_anchor', 'local_axis', 'velocity', 'omega', 'inv_inertia', 'inv_mass',
                   'beta', 'dt', 'valid'),
                  ('anchors', 'axes', 'error', 'relative_velocity', 'bias', 'response', 'impulse', 'velocity',
                   'omega', 'no_response'))
EPS = 2.**-23


def _row(tile, index):
    return tile.rows(index, 1)


def _diagonal(matrix, index):
    return _row(matrix, index).cols(index)


def _tangents(cx, direction, quat):
    magnitude = cx.binary('abs', direction.cols(1))
    choose_y = cx.binary('lt', magnitude, .5)
    candidate = cx.binary('fill', direction, 0.)
    cx.issue('copy', candidate.cols(1), choose_y)
    cx.issue('ge', candidate.cols(2), magnitude, .5)
    projection = cx.select(choose_y, direction.cols(1), direction.cols(2))
    parallel = _math._scale(cx, projection, direction)
    cx.issue('sub', candidate, candidate, parallel)
    first, length = emit_normalize3(cx, candidate)
    second = _math.emit_cross(cx, direction, first)
    result = tuple(_math.emit_rotate(cx, vector, quat) for vector in (first, second))
    _math._release(cx, magnitude, choose_y, candidate, projection, parallel, first, length, second)
    return result


def _outer(cx, target, left, right):
    """Write a 5x5 outer product from two strided columns."""
    pattern = _chol._pattern
    _chol._binary(cx, 'broadcast_mul', pattern(cx, target, 5, 5, 5, 1),
                  pattern(cx, left, 5, 5, cx.shapes[left.slot][-1], 0),
                  pattern(cx, right, 5, 5, 0, cx.shapes[right.slot][-1]))


def _gram(cx, left, right):
    result = cx.temp(5, 5)
    scratch = cx.temp(5, 5)
    for col in range(left.shape[1]):
        _outer(cx, scratch if col else result, left.cols(col), right.cols(col))
        if col:
            cx.issue('add', result, result, scratch)
    cx.release(scratch)
    return result


def _response(cx, arm, angular, inertia, mass):
    moments = []
    response = cx.temp(5, 5)
    for side in range(2):
        rows = cx.temp(5, 3)
        moments.append(rows)
        cx.issue('fill', rows, rows, 0.)
        for index in range(3):
            head, tail = (index + 1) % 3, (index + 2) % 3
            cx.issue('copy', _row(rows, index).cols(head), _row(arm, side).cols(tail))
            cx.issue('neg', _row(rows, index).cols(tail), _row(arm, side).cols(head))
        for index, vector in enumerate(angular):
            cx.issue('copy', _row(rows, index + 3), vector)
        weighted = cx.temp(5, 3)
        for index in range(5):
            product = _math.emit_mat_t_vec(cx, _row(inertia, side), _row(rows, index))
            cx.issue('copy', _row(weighted, index), product)
            cx.release(product)
        block = _gram(cx, weighted, rows)
        if side:
            cx.issue('add', response, response, block)
        else:
            cx.issue('copy', response, block)
        _math._release(cx, weighted, block)
    total = cx.binary('add', _row(mass, 0), _row(mass, 1))
    for index in range(3):
        diagonal = _diagonal(response, index)
        cx.issue('add', diagonal, diagonal, total)
    cx.release(total)
    return response, moments


def _rank_failure(cx, response):
    """Test A - 5 eps lambda_max I for positive definiteness.

    Normalized repeated squaring starts with all five directions, so no
    starting vector can miss the dominant eigenspace. The final trace
    quotient estimates lambda_max even for repeated leading eigenvalues.
    Each diagonal is also a Rayleigh quotient, exact for diagonal matrices.
    """
    power = cx.binary('copy', response)
    for step in range(15):
        trace = cx.binary('copy', _diagonal(power, 0))
        for index in range(1, 5):
            cx.issue('add', trace, trace, _diagonal(power, index))
        positive = cx.binary('ge', trace, 2.**-126)
        inverse = emit_recip_or(cx, trace, positive, 0.)
        _math._release(cx, positive, trace)
        pattern = _chol._pattern(cx, power, 5, 5, 5, 1)
        _chol._binary(cx, 'broadcast_mul', pattern, pattern, _chol._pattern(cx, inverse, 5, 5, 0, 0))
        cx.release(inverse)
        if step < 14:
            square = _gram(cx, power, power)
            cx.release(power)
            power = square
    cx.issue('mul', power, power, response)
    sums = cx.temp(5, 1)
    cx.issue('sum_cols', sums, power)
    shift = cx.binary('copy', _row(sums, 0))
    for index in range(1, 5):
        cx.issue('add', shift, shift, _row(sums, index))
    for index in range(5):
        diagonal = _diagonal(response, index)
        larger = cx.binary('greater', diagonal, shift)
        cx.issue('copy_if', shift, diagonal, larger)
        cx.release(larger)
    cx.issue('scale', shift, shift, 5 * EPS)
    cx.issue('copy', power, response)
    for index in range(5):
        diagonal = _diagonal(power, index)
        cx.issue('sub', diagonal, diagonal, shift)
    inverse, failed = _chol.emit_factor(cx, power)
    _math._release(cx, inverse, power, sums, shift)
    return failed


def _solve(cx, response, active, error, relative, beta, dt):
    failed = _rank_failure(cx, response)
    zero = cx.binary('fill', active, 0.)
    cx.issue('copy_if', active, zero, failed)
    lower = cx.binary('fill', response, 0.)
    for index in range(5):
        diagonal = _diagonal(lower, index)
        cx.issue('fill', diagonal, diagonal, 1.)
    mask = cx.binary('fill', response, 1.)
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, mask, 5, 5, 5, 1),
                  _chol._pattern(cx, mask, 5, 5, 5, 1), _chol._pattern(cx, active, 5, 5, 0, 0))
    cx.issue('copy_if', lower, response, mask)
    inverse, bad = _chol.emit_factor(cx, lower)
    cx.issue('copy_if', active, zero, bad)
    safe_dt = cx.select(active, dt, 1.)
    gain = emit_div(cx, beta, safe_dt, steps=2)
    bias = cx.temp(5, 1)
    impulse = cx.temp(5, 1)
    for index in range(5):
        term = cx.binary('mul', gain, _row(error, index))
        cx.issue('fill', _row(bias, index), term, 0.)
        cx.issue('copy_if', _row(bias, index), term, active)
        cx.issue('sub', term, zero, _row(relative, index))
        cx.issue('sub', term, term, _row(bias, index))
        cx.issue('fill', _row(impulse, index), term, 0.)
        cx.issue('copy_if', _row(impulse, index), term, active)
        cx.release(term)
    _chol.emit_solve(cx, lower, inverse, impulse)
    _math._release(cx, failed, zero, lower, mask, inverse, bad, safe_dt, gain)
    return bias, impulse


def _apply(cx, active, impulse, moments, velocity, omega, mass, inertia):
    linear = cx.binary('copy', velocity)
    spin = cx.binary('copy', omega)
    for side, rows in enumerate(moments):
        pair = cx.binary('copy' if side else 'neg', impulse)
        torque = cx.temp(1, 3)
        for col in range(3):
            _math._products(cx, torque.cols(col), ((_row(rows, index).cols(col), _row(pair, index))
                                                  for index in range(5)))
        delta = _math.emit_mat_vec(cx, _row(inertia, side), torque)
        for col in range(3):
            change = cx.binary('mul', _row(mass, side), _row(pair, col))
            for field, increment in ((linear, change), (spin, delta.cols(col))):
                target = _row(field, side).cols(col)
                nonzero = cx.binary('mask_bits', increment, 0x7fffffff)
                update = cx.binary('add', target, increment)
                retained = cx.select(active, update, target)
                cx.issue('copy_if', target, retained, nonzero)
                _math._release(cx, nonzero, update, retained)
            cx.release(change)
        _math._release(cx, torque, delta, pair, rows)
    return linear, spin


def emit(cx, xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid):
    arm = _math.emit_rotate(cx, local_anchor, xquat)
    anchors = cx.binary('add', xpos, arm)
    unit, length = emit_normalize3(cx, local_axis)
    axes = _math.emit_rotate(cx, unit, xquat)
    tangents = _tangents(cx, _row(unit, 0), _row(xquat, 0))
    axis = _row(axes, 1)
    alignment = _math.emit_dot3(cx, _row(axes, 0), axis)
    cutoff = cx.binary('fill', alignment, EPS**.5)
    active = cx.binary('greater', alignment, cutoff)
    lengths_ok = cx.binary('ge', length, 1e-15)
    for side in range(2):
        cx.issue('mul', active, active, _row(lengths_ok, side))
    enabled = cx.select(valid, active, 0.)
    _math._release(cx, unit, length, lengths_ok, alignment, cutoff, active)
    error, relative = cx.temp(5, 1), cx.temp(5, 1)
    point = _math.emit_cross(cx, omega, arm)
    cx.issue('add', point, point, velocity)
    for source, target in ((anchors, error), (point, relative)):
        for col in range(3):
            cx.issue('sub', _row(target, col), _row(source, 1).cols(col), _row(source, 0).cols(col))
    difference = cx.binary('sub', _row(omega, 1), _row(omega, 0))
    angular = []
    for index, tangent in enumerate(tangents, 3):
        angular.append(_math.emit_cross(cx, axis, tangent))
        tilt = _math.emit_dot3(cx, tangent, axis)
        rate = _math.emit_dot3(cx, angular[-1], difference)
        cx.issue('copy', _row(error, index), tilt)
        cx.issue('copy', _row(relative, index), rate)
        _math._release(cx, tilt, rate, tangent)
    response, moments = _response(cx, arm, angular, inv_inertia, inv_mass)
    _math._release(cx, arm, point, difference, *angular)
    bias, impulse = _solve(cx, response, enabled, error, relative, beta, dt)
    linear, spin = _apply(cx, enabled, impulse, moments, velocity, omega, inv_mass, inv_inertia)
    inactive = cx.binary('lt', enabled, .5)
    cx.release(enabled)
    return anchors, axes, error, relative, bias, response, impulse, linear, spin, inactive


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    inputs = [cx.temp(2, width) for width in (3, 4, 3, 3, 3, 3, 9, 1)]
    inputs.extend((cx.temp(1, 1), cx.temp(1, 1), cx.temp(1, 1, nl.int32)))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, ops)
        result = []
        for index, slot in enumerate(outputs):
            dtype = nl.int32 if index == 9 else nl.float32
            target = nl.ndarray(shapes[slot], dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[slot])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 10 + (np.int32,))
