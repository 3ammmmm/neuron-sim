"""Bounded universal joint on standalone, per-pair tensor ports."""

from math import pi, tau

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding

BINDING = Binding('max_universal_limits',
                  ('xpos', 'xquat', 'local_anchor', 'local_axis', 'velocity', 'omega', 'inv_inertia', 'inv_mass',
                   'limits', 'reference', 'beta', 'dt', 'valid', 'local_zero'),
                  ('coordinate', 'speed', 'active', 'bias', 'impulse', 'joint_impulse', 'velocity', 'omega',
                   'xpos', 'xquat', 'no_response'))
_SHAPES = ((2, 3), (2, 4), (2, 3), (2, 3), (2, 3), (2, 3), (2, 9), (2, 1), (2, 2), (2, 1),
           (1, 1), (1, 1), (1, 1), (2, 3))
_EPS = 2.**-23


def _row(tile, index):
    return tile.rows(index, 1)


def _stack(cx, *rows):
    result = cx.temp(len(rows), rows[0].shape[1])
    for index, row in enumerate(rows):
        cx.issue('copy', _row(result, index), row)
    return result


def _difference(cx, pair):
    return cx.binary('sub', _row(pair, 1), _row(pair, 0))


def _total(cx, pair):
    return cx.binary('add', _row(pair, 0), _row(pair, 1))


def _mask(cx, mask, value, fallback=0.):
    return cx.select(_math._join(cx, *([mask] * value.shape[1])), value, fallback)


def _coordinates(cx, quat, local_axis, local_zero, reference, valid):
    op = cx.binary
    unit, lengths = emit_normalize3(cx, local_axis)
    markers, norms = emit_normalize3(cx, local_zero)
    axes = _math.emit_rotate(cx, unit, quat)
    markers = _math.emit_rotate(cx, markers, quat)
    first, second = _row(axes, 0), _row(axes, 1)
    normal = _math.emit_cross(cx, first, second)
    square = _math.emit_dot3(cx, normal, normal)
    dual = _stack(cx, _math.emit_cross(cx, second, normal), _math.emit_cross(cx, normal, first))
    sine = op('neg', _math.emit_dot3(cx, markers, _stack(cx, normal, normal)))
    cosine = _math.emit_dot3(cx, markers, _stack(cx, _row(dual, 1), _row(dual, 0)))
    radius = op('add', op('mul', sine, sine), op('mul', cosine, cosine))
    threshold = op('scale', square, _EPS)
    regular = op('greater', radius, _stack(cx, threshold, threshold))
    regular = op('mul', regular, op('mul', op('ge', lengths, 1e-15), op('ge', norms, 1e-15)))
    enabled = op('mul', valid, op('greater', square, op('fill', square, _EPS)))
    enabled = op('mul', enabled, op('mul', _row(regular, 0), _row(regular, 1)))
    inverse = emit_recip_or(cx, square, enabled, 0.)
    gradient = _math._scale(cx, _stack(cx, inverse, inverse), dual)
    angle = emit_atan2(cx, sine, cosine)
    turns = op('scale', op('offset', op('sub', reference, angle), pi), 1. / tau)
    magnitude = op('abs', turns)
    rounded = op('offset', op('offset', magnitude, 2.**23), -(2.**23))
    rounded = cx.select(op('lt', magnitude, 2.**23), rounded, magnitude)
    nearest = cx.select(op('lt', turns, 0.), op('neg', rounded), rounded)
    whole = op('sub', nearest, op('greater', nearest, turns))
    coordinate = op('add', angle, op('scale', whole, tau))
    return coordinate, gradient, normal, _math.emit_dot3(cx, first, second), enabled


def _trace(cx, matrix):
    diagonal = [_row(matrix, index).cols(index) for index in range(4)]
    return cx.binary('add', cx.binary('add', *diagonal[:2]), cx.binary('add', *diagonal[2:]))


def _spectral_scale(cx, matrix):
    """Trace-normalized repeated squaring; retain all maximal eigenspaces."""
    power = cx.binary('copy', matrix)
    normalized = cx.temp(4, 4)
    scratch = cx.temp(4, 4)
    product = _chol._pattern(cx, scratch, 4, 4, 4, 1)
    for iteration in range(21):
        trace = _trace(cx, power)
        positive = cx.binary('ge', trace, 2.**-126)
        inverse = emit_recip_or(cx, trace, positive, 0.)
        _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, normalized, 4, 4, 4, 1),
                      _chol._pattern(cx, power, 4, 4, 4, 1), _chol._pattern(cx, inverse, 4, 4, 0, 0))
        _math._release(cx, trace, positive, inverse)
        if iteration == 20:
            break
        for column in range(4):
            _chol._binary(cx, 'broadcast_mul', product, _chol._pattern(cx, normalized, 4, 4, 4, 1),
                          _chol._pattern(cx, _row(normalized, column), 4, 4, 0, 1))
            _chol._binary(cx, 'rhs_sum', _chol._pattern(cx, power.cols(column), 4, 1, 4, 1), product, None)
    _math._release(cx, power, scratch)
    products = cx.binary('mul', matrix, normalized)
    cx.release(normalized)
    sums = cx.temp(4, 1)
    cx.issue('sum_cols', sums, products)
    return cx.binary('add', _total(cx, sums.rows(0, 2)), _total(cx, sums.rows(2, 2)))


def _joint(cx, arm, normal, gradient, inertia, mass, velocity, omega, error, gain, enabled):
    """Store unsigned end rows; the end sign cancels in the Gram matrix."""
    op = cx.binary
    zero = op('fill', mass, 0.)
    negative = op('neg', arm)
    rows = [_math._join(cx, zero, arm.cols(2), negative.cols(1)),
            _math._join(cx, negative.cols(2), zero, arm.cols(0)),
            _math._join(cx, arm.cols(1), negative.cols(0), zero),
            op('neg', _stack(cx, normal, normal))]
    for axis in range(2):
        direction = _row(gradient, axis)
        rows.append(_stack(cx, direction, direction))
    weighted = [_math.emit_mat_vec(cx, inertia, row) for row in rows]
    response = cx.temp(4, 4)
    rhs = cx.temp(4, 3)
    total_mass = _total(cx, mass)
    coupling = []
    for index, row in enumerate(rows[:4]):
        relative = _math.emit_dot3(cx, row, omega)
        if index < 3:
            relative = op('add', relative, velocity.cols(index))
        residual = op('add', _difference(cx, relative), op('mul', gain, error.cols(index)))
        cx.issue('neg', _row(rhs, index).cols(0), residual)
        for column in range(index + 1):
            entry = _total(cx, _math.emit_dot3(cx, row, weighted[column]))
            if index == column and index < 3:
                entry = op('add', entry, total_mass)
            cx.issue('copy', _row(response, index).cols(column), entry)
            if index != column:
                cx.issue('copy', _row(response, column).cols(index), entry)
        pair = [_total(cx, _math.emit_dot3(cx, row, spin)) for spin in weighted[4:]]
        coupling.append(pair)
        cx.issue('copy', _row(rhs, index).cols(1, 2), _math._join(cx, *pair))

    cutoff = op('scale', _spectral_scale(cx, response), 4 * _EPS)
    shifted = op('copy', response)
    for index in range(4):
        diagonal = _row(shifted, index).cols(index)
        cx.issue('sub', diagonal, diagonal, cutoff)
    _, failed = _chol.emit_factor(cx, shifted)
    enabled = op('mul', enabled, op('lt', failed, .5))
    for index in range(4):
        for column in range(index + 1):
            entry = _row(response, index).cols(column)
            cx.issue('copy', entry, cx.select(enabled, entry, float(index == column)))
    inverse, failed = _chol.emit_factor(cx, response)
    enabled = op('mul', enabled, op('lt', failed, .5))
    _chol.emit_solve(cx, response, inverse, rhs)
    direct = [[_total(cx, _math.emit_dot3(cx, row, spin)) for spin in weighted[4:]] for row in rows[4:]]
    reduced = []
    for axis in range(2):
        feedback = cx.temp(1, 2)
        _math._products(cx, feedback, ((_math._join(cx, pair[axis], pair[axis]), _row(rhs, index).cols(1, 2))
                                      for index, pair in enumerate(coupling)))
        reduced.append(op('sub', _math._join(cx, *direct[axis]), feedback))
    return enabled, rhs, weighted, reduced, [direct[0][0], direct[1][1]]


def _limits(cx, coordinate, limits, gain, enabled, reduced, diagonal):
    op = cx.binary
    gap = _math._join(cx, op('sub', coordinate, limits.cols(0)), op('sub', limits.cols(1), coordinate))
    active = op('le', gap, 0.)
    used = op('ge', op('add', active.cols(0), active.cols(1)), 1.)
    first, second = (_row(used, axis) for axis in range(2))
    scales = [op('mul', _row(used, axis), diagonal[axis]) for axis in range(2)]
    scale = cx.select(op('greater', *scales), *scales)
    cutoff = op('scale', scale, 2 * _EPS)
    pivots = [op('sub', cx.select(_row(used, axis), reduced[axis].cols(axis), scale), cutoff)
              for axis in range(2)]
    cross = cx.select(op('mul', first, second), reduced[1].cols(0), 0.)
    positive = op('greater', op('mul', *pivots), op('mul', cross, cross))
    regular = op('mul', positive, op('greater', pivots[0], op('fill', scale, 0.)))
    enabled = cx.select(op('lt', op('add', first, second), .5), enabled, op('mul', enabled, regular))
    active = op('mul_rows', active, _math._join(cx, enabled, enabled))
    bias = cx.select(active, op('mul_rows', op('neg', gap), _math._join(cx, gain, gain)), 0.)
    return enabled, active, bias


def _sweep(cx, reduced, projected, active, bias, iterations):
    op = cx.binary
    zero = op('fill', projected.cols(0), 0.)
    impulse = [[zero, zero], [zero, zero]]
    net = [zero, zero]
    inverse = []
    for axis in range(2):
        sides = _row(active, axis)
        used = op('ge', op('add', sides.cols(0), sides.cols(1)), 1.)
        inverse.append(emit_recip_or(cx, reduced[axis].cols(axis), used, 0.))
    for _ in range(iterations):
        for axis in range(2):
            for side in range(2):
                delta = op('add', *(op('mul', reduced[axis].cols(index), net[index]) for index in range(2)))
                rate = op('add', projected.cols(axis), delta)
                residual = op('add' if side else 'sub', _row(bias, axis).cols(side), rate)
                previous = impulse[axis][side]
                candidate = op('add', previous, op('mul', residual, inverse[axis]))
                positive = op('mul', _row(active, axis).cols(side), op('greater', candidate, zero))
                updated = cx.select(positive, candidate, 0.)
                net[axis] = op('sub' if side else 'add', net[axis], op('sub', updated, previous))
                impulse[axis][side] = updated
    return _stack(cx, *(_math._join(cx, *pair) for pair in impulse)), net


def _signed(cx, scalar):
    return _stack(cx, cx.binary('neg', scalar), scalar)


def _rates(cx, gradient, omega):
    relative = _difference(cx, omega)
    return _math.emit_dot3(cx, gradient, _stack(cx, relative, relative))


def emit(cx, xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass,
         limits, reference, beta, dt, valid, local_zero, iterations=8):
    op = cx.binary
    coordinate, gradient, normal, dot, enabled = _coordinates(cx, xquat, local_axis, local_zero, reference,
                                                             op('copy', valid))
    arm = _math.emit_rotate(cx, local_anchor, xquat)
    error = _math._join(cx, _difference(cx, op('add', xpos, arm)), dot)
    gain = op('mul', beta, emit_recip_or(cx, dt, enabled, 0.))
    enabled, rhs, weighted, reduced, diagonal = _joint(cx, arm, normal, gradient, inv_inertia, inv_mass,
                                                       velocity, omega, error, gain, enabled)
    enabled, active, bias = _limits(cx, coordinate, limits, gain, enabled, reduced, diagonal)
    rotation = omega
    for index in range(4):
        rotation = _math.emit_scale_add(cx, rotation, _signed(cx, _row(rhs, index).cols(0)), weighted[index])
    projected = _rates(cx, gradient, rotation)
    rates = _math._join(cx, _row(projected, 0), _row(projected, 1))
    impulse, net = _sweep(cx, reduced, rates, active, bias, iterations)
    joint = []
    for index in range(4):
        row = _row(rhs, index)
        correction = op('add', op('mul', row.cols(1), net[0]), op('mul', row.cols(2), net[1]))
        joint.append(op('sub', row.cols(0), correction))
        rotation = _math.emit_scale_add(cx, rotation, _signed(cx, op('neg', correction)), weighted[index])
    for axis in range(2):
        rotation = _math.emit_scale_add(cx, rotation, _signed(cx, net[axis]), weighted[4 + axis])
    reaction = _math._join(cx, *joint[:3])
    linear = _math.emit_scale_add(cx, velocity, inv_mass, _signed(cx, reaction))
    magnitude = cx.temp(2, 1)
    cx.issue('sum_cols', magnitude, op('abs', inv_inertia))
    dynamic = op('greater', op('add', magnitude, op('abs', inv_mass)), op('fill', inv_mass, 0.))
    mask = op('mul_rows', dynamic, enabled)
    step = _stack(cx, dt, dt)
    position = _math.emit_scale_add(cx, xpos, step, linear)
    direction, speed = emit_normalize3(cx, rotation)
    delta = _math.emit_axis_angle_to_quat(cx, direction, op('mul', speed, step))
    orientation = _math._normalize_quat(cx, _math.emit_quat_mul(cx, delta, xquat))
    pair = _stack(cx, enabled, enabled)
    return (cx.select(pair, coordinate, 0.), cx.select(pair, _rates(cx, gradient, omega), 0.), active, bias, impulse,
            _mask(cx, enabled, _math._join(cx, *joint)), _mask(cx, mask, linear, velocity),
            _mask(cx, mask, rotation, omega), _mask(cx, mask, position, xpos), _mask(cx, mask, orientation, xquat),
            op('lt', enabled, .5))


def build(m=None, G=1, *, iterations=8):
    if not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError('expected positive integer iterations')
    if m is not None:
        return m.cache((__name__, G, iterations), lambda: build(G=G, iterations=iterations))
    cx = _conv.Context(G)
    inputs = tuple(cx.temp(*shape, nl.int32 if name == 'valid' else nl.float32)
                   for name, shape in zip(BINDING.reads, _SHAPES, strict=True))
    results = emit(cx, *inputs, iterations)
    outputs = []
    for name, value in zip(BINDING.writes, results, strict=True):
        if name in ('active', 'no_response'):
            flag = cx.temp(*value.shape, nl.int32)
            cx.issue('copy', flag, value)
            value = flag
        outputs.append(value.slot)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass,
               limits, reference, beta, dt, valid, local_zero):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass,
                                        limits, reference, beta, dt, valid, local_zero)):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, ops)
        returned = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            returned.append(out)
        return tuple(returned)

    types = tuple(np.int32 if name == 'valid' else np.float32 for name in BINDING.reads)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:len(inputs)], types)
