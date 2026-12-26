"""Moving point constraints, with a resident mass-weighted orthogonal solve."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.constraint.maximal.maxcoord_moving_loop.static import BINDING
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.runtime import conv as _conv


def _zeros(cx, rows, width):
    tile = cx.temp(rows, width)
    cx.issue('fill', tile, tile, 0.)
    return tile


def _product(cx, left, right, transpose=False):
    """Matrix times vector; allow flattened object/component vectors."""
    rows, width = left.shape
    pitch = cx.shapes[left.slot][-1]
    height, length = (width, rows) if transpose else (rows, width)
    strides = (1, pitch) if transpose else (pitch, 1)
    terms = cx.temp(height, length)
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, terms, height, length, length, 1),
                  _chol._pattern(cx, left, height, length, *strides),
                  _chol._pattern(cx, right, height, length, 0, 1))
    result = cx.temp(height, 1)
    cx.issue('sum_cols', result, terms)
    cx.release(terms)
    return result


def _reshape(cx, value, rows, width):
    result = cx.temp(rows, width)
    ones = cx.binary('fill', result, 1.)
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, result, rows, width, width, 1),
                  _chol._pattern(cx, value, rows, width, width, 1), _chol._pattern(cx, ones, rows, width, width, 1))
    cx.release(ones)
    return result


def _scaled(cx, matrix, scale):
    rows, width = matrix.shape
    result = cx.temp(rows, width)
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, result, rows, width, width, 1),
                  _chol._pattern(cx, matrix, rows, width, cx.shapes[matrix.slot][-1], 1),
                  _chol._pattern(cx, scale, rows, width, int(scale.shape[0] > 1), 0))
    return result


def _square(cx, row):
    terms = cx.binary('mul', row, row)
    result = cx.temp(row.shape[0], 1)
    cx.issue('sum_cols', result, terms)
    cx.release(terms)
    return result


def _exact_seed(cx, value):
    return cx.binary('rsqrt_exact', value)


def _root(cx, value):
    zero = cx.binary('le', value, 0.)
    one = cx.binary('fill', value, 1.)
    safe = cx.select(zero, one, value)
    inverse = emit_rsqrt(cx, safe, seed=_exact_seed, steps=0)
    result = cx.binary('mul', value, inverse)
    _release(cx, zero, one, safe, inverse)
    return result


def _inertia(cx, inertia):
    lower = cx.temp(*inertia.shape)
    for body in range(inertia.shape[0]):
        matrix = _reshape(cx, inertia.rows(body, 1), 3, 3)
        inverse, locked = _chol.emit_factor(cx, matrix)
        flat = _reshape(cx, matrix, 1, 9)
        enabled = cx.binary('le', locked, 0.)
        factor = _scaled(cx, flat, enabled)
        cx.issue('copy', lower.rows(body, 1), factor)
        _release(cx, matrix, inverse, locked, flat, enabled, factor)
    return lower


def _eliminate(cx, target, basis, coefficients):
    rows, width = target.shape
    update = cx.temp(rows, width)
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, update, rows, width, width, 1),
                  _chol._pattern(cx, coefficients, rows, width, 1, 0),
                  _chol._pattern(cx, basis, rows, width, 0, 1))
    cx.issue('sub', target, target, update)
    cx.release(update)


def _factor(cx, weighted, active):
    """Reduce [W | I] to responsive [Q | Z] and null [0 | N] rows.

    Each dependent pivot supplies a left-null direction. Remove it from
    *all* dual rows, including earlier pivots, for minimum-norm reactions.
    Then Z W = Q, Q Q' = I on responsive rows and (W W')+ = Z' Z.
    """
    size, width = weighted.shape
    dual = _zeros(cx, size, size)
    null = _zeros(cx, size, size)
    degenerate = _zeros(cx, 1, 1)
    norms = _square(cx, weighted)
    negative = cx.binary('neg', norms)
    flat = _reshape(cx, negative, 1, size)
    cutoff = cx.temp(1, 1)
    cx.issue('min_cols', cutoff, flat)
    cx.issue('scale', cutoff, cutoff, -(max(size, width) * 2.**-23)**2)
    _release(cx, norms, negative, flat)
    for index in range(size):
        pivot = dual.rows(index, 1)
        cx.issue('fill', pivot.cols(index), pivot.cols(index), 1.)
    for index in range(size):
        row = weighted.rows(index, 1)
        pivot = dual.rows(index, 1)
        square = _square(cx, row)
        keep = cx.binary('greater', square, cutoff)
        missing = cx.binary('greater', active.rows(index, 1), keep)
        cx.issue('copy_if', degenerate, missing, missing)
        other = _square(cx, pivot)
        norm = cx.select(keep, square, other)
        inverse = emit_rsqrt(cx, norm, seed=_exact_seed, steps=0)
        response = cx.select(keep, inverse, 0.)
        rejected = cx.binary('sub', inverse, response)
        unit = _scaled(cx, row, response)
        source = _scaled(cx, pivot, response)
        kernel = _scaled(cx, pivot, rejected)
        _release(cx, square, keep, missing, other, norm, inverse, response, rejected)
        cx.issue('copy', row, unit)
        cx.issue('copy', pivot, source)
        cx.issue('copy', null.rows(index, 1), kernel)
        tail = size - index - 1
        if tail:
            remaining = weighted.rows(index + 1, tail)
            coefficients = _product(cx, remaining, unit)
            _eliminate(cx, remaining, unit, coefficients)
            _eliminate(cx, dual.rows(index + 1, tail), source, coefficients)
            cx.release(coefficients)
        projection = _product(cx, dual, kernel)
        _eliminate(cx, dual, kernel, projection)
        _release(cx, unit, source, kernel, projection)
    cx.release(cutoff)
    return dual, null, degenerate


def _conflict(cx, null, error):
    size = null.shape[0]
    outside = _product(cx, null, error)
    flat = _reshape(cx, error, 1, size)
    square = _square(cx, flat)
    length = _root(cx, square)
    cx.issue('offset', length, length, 1.)
    cx.issue('scale', length, length, 2.**-19)
    cx.issue('mul', length, length, length)
    total = _product(cx, outside, outside, True)
    flag = cx.binary('greater', total, length)
    _release(cx, outside, flat, square, length, total)
    return flag


def _endpoints(cx, dynamic, support, indices):
    result = cx.temp(len(indices), dynamic.shape[1])
    count = dynamic.shape[0]
    for link, body in enumerate(indices):
        source = dynamic.rows(body, 1) if body < count else support.rows(body - count, 1)
        cx.issue('copy', result.rows(link, 1), source)
    return result


def _masked(cx, value, valid):
    result = _zeros(cx, *value.shape)
    for axis in range(value.shape[1]):
        cx.issue('copy_if', result.cols(axis), value.cols(axis), valid)
    return result


def _geometry(cx, fields, ends, linear, lower):
    count = linear.shape[0]
    rotation = _math.emit_quat_to_mat(cx, fields['xquat'])
    world = _math.emit_mat_mat(cx, rotation, lower)
    cx.release(rotation)
    weighted = _zeros(cx, len(ends) * 3, count * 6)
    arms, points = [], []
    for side, indices in enumerate(zip(*ends, strict=True)):
        quat = _endpoints(cx, fields['xquat'], fields['support_xquat'], indices)
        point = _endpoints(cx, fields['xpos'], fields['support_xpos'], indices)
        arm = _math.emit_rotate(cx, fields['local_anchor'].cols(3 * side, 3), quat)
        cx.issue('add', point, point, arm)
        arms.append(_masked(cx, arm, fields['valid']))
        points.append(point)
        _release(cx, quat, arm)
        for link, body in enumerate(indices):
            if body >= count:
                continue
            block = weighted.rows(3 * link, 3).cols(6 * body, 6)
            lever = arms[side].rows(link, 1)
            factor = world.rows(body, 1)
            for axis in range(3):
                head, tail = (axis + 1) % 3, (axis + 2) % 3
                row = block.rows(axis, 1)
                cx.issue('copy_if', row.cols(axis), linear.rows(body, 1), fields['valid'].rows(link, 1))
                first = _scaled(cx, factor.cols(3 * head, 3), lever.cols(tail))
                second = _scaled(cx, factor.cols(3 * tail, 3), lever.cols(head))
                cx.issue('sub', row.cols(3, 3), first, second)
                _release(cx, first, second)
            if side == 0:
                cx.issue('neg', block, block)
    difference = cx.binary('sub', points[1], points[0])
    gap = _masked(cx, difference, fields['valid'])
    _release(cx, *points, difference)
    return world, weighted, arms, gap


def _speed(cx, fields, ends, arms):
    speeds = []
    for side, indices in enumerate(zip(*ends, strict=True)):
        velocity = _endpoints(cx, fields['velocity'], fields['support_velocity'], indices)
        omega = _endpoints(cx, fields['omega'], fields['support_omega'], indices)
        spin = _math.emit_cross(cx, omega, arms[side])
        cx.issue('add', velocity, velocity, spin)
        speeds.append(velocity)
        _release(cx, omega, spin)
    difference = cx.binary('sub', speeds[1], speeds[0])
    result = _masked(cx, difference, fields['valid'])
    _release(cx, *speeds, difference)
    return result


def _commit(cx, state, change):
    total = cx.binary('add', state, change)
    magnitude = cx.binary('abs', change)
    cx.issue('copy_if', state, total, magnitude)
    _release(cx, total, magnitude)


def _round(cx, fields, ends, active, linear, lower, final):
    world, weighted, arms, gap = _geometry(cx, fields, ends, linear, lower)
    original = cx.binary('copy', weighted)
    dual, null, degenerate = _factor(cx, weighted, active)
    error = _speed(cx, fields, ends, arms) if final else gap
    weights = _product(cx, dual, error)
    cx.issue('neg', weights, weights)
    delta = _product(cx, weighted, weights, True)
    residual = _product(cx, original, delta)
    initial = _reshape(cx, error, weighted.shape[0], 1)
    cx.issue('add', residual, residual, initial)
    refinement = _product(cx, dual, residual)
    update = _product(cx, weighted, refinement, True)
    cx.issue('sub', delta, delta, update)
    cx.issue('sub', weights, weights, refinement)
    _release(cx, initial, original, residual, refinement, update)
    multipliers = _product(cx, dual, weights, True)
    links = _reshape(cx, multipliers, len(ends), 3)
    load = _masked(cx, links, fields['valid'])
    change = _reshape(cx, delta, linear.shape[0], 6)
    translation = _scaled(cx, change.cols(0, 3), linear)
    spin = _math.emit_mat_vec(cx, world, change.cols(3, 3))
    _release(cx, dual, weighted, weights, multipliers, links, delta, change, world)
    reaction = fields['support_impulse' if final else 'support_correction']
    for side, indices in enumerate(zip(*ends, strict=True)):
        torque = _math.emit_cross(cx, arms[side], load)
        wrench = _math._join(cx, load, torque)
        for link, body in enumerate(indices):
            if body >= linear.shape[0]:
                target = reaction.rows(body - linear.shape[0], 1)
                cx.issue('add' if side else 'sub', target, target, wrench.rows(link, 1))
        _release(cx, wrench, torque)
    if final:
        _commit(cx, fields['velocity'], translation)
        _commit(cx, fields['omega'], spin)
        fields['impulse'] = load
        fields['position_residual'] = gap
        fields['velocity_residual'] = _speed(cx, fields, ends, arms)
        fields['degenerate'] = degenerate
        fields['position_conflict'] = _conflict(cx, null, gap)
        fields['velocity_conflict'] = _conflict(cx, null, error)
        cx.release(error)
    else:
        cx.issue('add', fields['correction'], fields['correction'], load)
        _commit(cx, fields['xpos'], translation)
        axis, angle = emit_normalize3(cx, spin)
        delta_quat = _math.emit_axis_angle_to_quat(cx, axis, angle)
        rotated = _math.emit_quat_mul(cx, delta_quat, fields['xquat'])
        square = _square(cx, rotated)
        inverse = emit_rsqrt(cx, square, seed=_exact_seed, steps=0)
        unit = _scaled(cx, rotated, inverse)
        _release(cx, square, inverse)
        for col in range(4):
            cx.issue('copy_if', fields['xquat'].cols(col), unit.cols(col), angle)
        _release(cx, axis, angle, delta_quat, rotated, unit, load, degenerate, gap)
    _release(cx, *arms, null, translation, spin)


def emit(cx, fields, ends, iterations):
    """Update resident state and append diagnostics; return the position loop slice."""
    linear = _root(cx, fields['inv_mass'])
    lower = _inertia(cx, fields['inv_inertia'])
    fields['correction'] = _zeros(cx, len(ends), 3)
    for name in ('support_correction', 'support_impulse'):
        fields[name] = _zeros(cx, fields['support_xpos'].shape[0], 6)
    mask = cx.temp(len(ends), 3)
    for col in range(3):
        cx.issue('copy', mask.cols(col), fields['valid'])
    active = _reshape(cx, mask, len(ends) * 3, 1)
    cx.release(mask)
    start = len(cx.ops)
    before = cx.instructions.copy()
    if iterations:
        _round(cx, fields, ends, active, linear, lower, False)
        for engine, count in before.items():
            cx.instructions[engine] += (iterations - 1) * (cx.instructions[engine] - count)
    stop = len(cx.ops)
    _round(cx, fields, ends, active, linear, lower, True)
    _release(cx, linear, lower, active)
    for name in BINDING.writes[-3:]:
        flag = cx.temp(1, 1, nl.int32)
        cx.issue('copy', flag, fields[name])
        cx.release(fields[name])
        fields[name] = flag
    return start, stop


def build(m=None, G=1, *, ndynamic, nsupport, body_id, iterations):
    indices = np.asarray(body_id)
    if indices.ndim != 2 or indices.shape[1] != 2 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError('expected integer endpoint pairs')
    ends = tuple(map(tuple, indices.tolist()))
    if min(ndynamic, nsupport, len(ends)) < 1:
        raise ValueError('expected nonempty dynamic, support and link ports')
    if any(left == right or min(left, right) < 0 or max(left, right) >= ndynamic + nsupport for left, right in ends):
        raise ValueError('expected distinct in-range endpoints')
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    iterations = int(iterations)
    if m is not None:
        return m.cache((__name__, G, ndynamic, nsupport, ends, iterations),
                       lambda: build(G=G, ndynamic=ndynamic, nsupport=nsupport, body_id=indices, iterations=iterations))
    cx = _conv.Context(G)
    ports = ([(ndynamic, width) for width in (3, 4, 3, 3, 1, 9)] +
             [(nsupport, width) for width in (3, 4, 3, 3)] + [(len(ends), 6), (len(ends), 1)])
    fields = {name: cx.temp(*shape, nl.int32 if name == 'valid' else nl.float32)
              for name, shape in zip(BINDING.reads, ports, strict=True)}
    start, stop = emit(cx, fields, ends, iterations)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')
    setup, body, final = tuple(cx.ops[:start]), tuple(cx.ops[start:stop]), tuple(cx.ops[stop:])
    outputs = tuple(fields[name].slot for name in BINDING.writes)
    shapes, dtypes = tuple(cx.shapes), tuple(cx.dtypes)
    cx.instructions['DMA'] = len(ports) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, velocity, omega, inv_mass, inv_inertia, support_xpos, support_xquat,
               support_velocity, support_omega, local_anchor, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (xpos, xquat, velocity, omega, inv_mass, inv_inertia, support_xpos, support_xquat,
                  support_velocity, support_omega, local_anchor, valid)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, setup)

        def position(index):
            _chol.execute_ops(slots, body)

        if iterations:
            nl.fori_loop(0, iterations, position, unroll=False)
        _chol.execute_ops(slots, final)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(ports)], (np.float32,) * 11 + (np.int32,))
