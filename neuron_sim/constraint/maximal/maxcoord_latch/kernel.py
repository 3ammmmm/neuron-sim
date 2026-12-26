"""One switchable six-row frame constraint per independent (partition, group)."""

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
from neuron_sim.constraint.maximal.maxcoord_latch.static import BINDING


def _copy_if(cx, dst, src, mask):
    cx.ops.append(('copy_lanes', dst.ref(), src.ref(), mask.ref()))
    cx.instructions['Vector'] += 1


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'copy_lanes':
            dst = _conv._view(slots, dest)
            mask = _conv._view(slots, right).view(nl.uint32)
            if mask.shape[2] != dst.shape[2]:
                mask = mask.broadcast(2, dst.shape[2])
            if mask.shape[3] != dst.shape[3]:
                mask = mask.broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=_conv._view(slots, left), predicate=mask)
        else:
            _chol.execute_ops(slots, ((op, dest, left, right),))


def _difference(cx, pair):
    return cx.binary('sub', pair.rows(1, 1), pair.rows(0, 1))


def _frames(cx, captured, held):
    fields = cx.fields
    frame = _math.emit_quat_mul(cx, fields['xquat'], fields['local_quat'])
    base = frame.rows(0, 1)
    other = frame.rows(1, 1)
    arm = _math.emit_rotate(cx, fields['local_pos'], fields['xquat'])
    offset = _difference(cx, fields['xpos'])
    cx.issue('add', offset, offset, arm.rows(1, 1))
    cx.issue('sub', offset, offset, arm.rows(0, 1))
    inverse = _math.emit_quat_inv(cx, base)
    position = _math.emit_rotate(cx, offset, inverse)
    product = _math.emit_quat_mul(cx, inverse, other)
    rotation = _math._normalize_quat(cx, product)
    _math._release(cx, product, offset, inverse)
    for name, sample in (('ref_pos', position), ('ref_quat', rotation)):
        saved = cx.binary('fill', sample, 0.)
        if name == 'ref_quat':
            cx.issue('fill', saved.cols(0), saved.cols(0), 1.)
        _copy_if(cx, saved, sample, captured)
        _copy_if(cx, saved, fields[name], held)
        fields[name] = saved
        cx.release(sample)
    transport = _math.emit_rotate(cx, fields['ref_pos'], base)
    cx.issue('add', arm.rows(0, 1), arm.rows(0, 1), transport)
    unit = _math._normalize_quat(cx, fields['ref_quat'])
    target = _math.emit_quat_mul(cx, base, unit)
    inv_target = _math.emit_quat_inv(cx, target)
    delta = _math.emit_quat_mul(cx, other, inv_target)
    _math._release(cx, frame, transport, unit, target, inv_target)
    return arm, delta


def _rotation_error(cx, delta):
    """Choose the first largest axis component for an exact half turn."""
    largest = cx.binary('copy', delta.cols(1))
    magnitude = cx.binary('abs', largest)
    for col in (2, 3):
        candidate = cx.binary('abs', delta.cols(col))
        bigger = cx.binary('greater', candidate, magnitude)
        cx.issue('copy_if', largest, delta.cols(col), bigger)
        cx.issue('copy_if', magnitude, candidate, bigger)
        _math._release(cx, candidate, bigger)
    scalar = cx.binary('abs', delta.cols(0))
    tie = cx.binary('le', scalar, 0.)
    sign = cx.select(tie, largest, delta.cols(0))
    flip = cx.binary('lt', sign, 0.)
    vector = delta.cols(1, 3)
    negative = cx.binary('neg', vector)
    _copy_if(cx, vector, negative, flip)
    axis, sine = emit_normalize3(cx, vector)
    angle = emit_atan2(cx, sine, scalar)
    cx.issue('scale', angle, angle, 2.)
    result = _math._scale(cx, angle, axis)
    _math._release(cx, largest, magnitude, scalar, tie, sign, flip, negative, axis, sine, angle)
    return result


def _six(cx, name, linear, angular, mask):
    combined = _math._join(cx, linear, angular)
    result = cx.binary('fill', combined, 0.)
    _copy_if(cx, result, combined, mask)
    cx.fields[name] = result
    _math._release(cx, combined, linear, angular)


def _response(cx, arm, locked):
    inertia = cx.fields['inv_inertia']
    mass = cx.fields['inv_mass']
    skew = cx.temp(2, 9)
    cx.issue('fill', skew, skew, 0.)
    for axis in range(3):
        first, second = (axis + 1) % 3, (axis + 2) % 3
        cx.issue('neg', skew.cols(3 * first + second), arm.cols(axis))
        cx.issue('copy', skew.cols(3 * second + first), arm.cols(axis))
    coupling = _math.emit_mat_mat(cx, skew, inertia)
    cx.issue('neg', coupling, coupling)
    linear = _math.emit_mat_mat(cx, coupling, skew)
    total = cx.binary('add', mass.rows(0, 1), mass.rows(1, 1))
    matrix = cx.temp(6, 6)
    for block, row, col in ((linear, 0, 0), (coupling, 0, 3), (inertia, 3, 3)):
        for axis in range(3):
            dest = matrix.rows(row + axis, 1).cols(col, 3)
            part = block.cols(3 * axis, 3)
            cx.issue('add', dest, part.rows(0, 1), part.rows(1, 1))
            if block is linear:
                cx.issue('add', dest.cols(axis), dest.cols(axis), total)
            if block is coupling:
                for index in range(3):
                    cx.issue('copy', matrix.rows(3 + index, 1).cols(axis), dest.cols(index))
    _math._release(cx, total, skew, coupling, linear)
    response = cx.binary('fill', matrix, 0.)
    _copy_if(cx, response, matrix, locked)
    cx.fields['response'] = response
    return matrix


def _solve(cx, matrix, locked):
    fields = cx.fields
    absolute = cx.binary('abs', matrix)
    cx.issue('neg', absolute, absolute)
    minima = cx.temp(6, 1)
    cx.issue('min_cols', minima, absolute)
    cx.release(absolute)
    cutoff = cx.binary('copy', minima.rows(0, 1))
    for row in range(1, 6):
        value = minima.rows(row, 1)
        smaller = cx.binary('greater', cutoff, value)
        cx.issue('copy_if', cutoff, value, smaller)
        cx.release(smaller)
    cx.issue('scale', cutoff, cutoff, -6. * 2.**-23)
    cx.release(minima)
    active = cx.binary('copy', locked)

    def guard(column, work):
        if column < 5:
            pivot = work.rows(column + 1, 1).cols(column + 1)
            good = cx.binary('greater', pivot, cutoff)
            cx.issue('mul', active, active, good)
            safe = cx.select(active, pivot, 1.)
            cx.issue('copy', pivot, safe)
            _math._release(cx, good, safe)

    guard(-1, matrix)
    inverse, failed = _chol.emit_factor(cx, matrix, after_column=guard)
    _math._release(cx, failed, cutoff)
    gain = emit_recip_or(cx, fields['dt'], active, 0.)
    cx.issue('mul', gain, gain, fields['beta'])
    bias = _math._scale(cx, gain, fields['error'])
    rhs = cx.binary('add', fields['relative_velocity'], bias)
    cx.issue('neg', rhs, rhs)
    _math._release(cx, bias, gain)
    solution = cx.temp(6, 1)
    for row in range(6):
        cx.issue('copy', solution.rows(row, 1), rhs.cols(row))
    _chol.emit_solve(cx, matrix, inverse, solution)
    for row in range(6):
        cx.issue('copy', rhs.cols(row), solution.rows(row, 1))
    impulse = cx.binary('fill', rhs, 0.)
    _copy_if(cx, impulse, rhs, active)
    fields['impulse'] = impulse
    _math._release(cx, rhs, solution, matrix, inverse)
    return active


def _commit(cx, arm, active):
    fields = cx.fields
    mass, inertia = fields['inv_mass'], fields['inv_inertia']
    pair = cx.temp(2, 6)
    cx.issue('neg', pair.rows(0, 1), fields['impulse'])
    cx.issue('copy', pair.rows(1, 1), fields['impulse'])
    force = pair.cols(0, 3)
    linear = _math.emit_scale_add(cx, fields['velocity'], mass, force)
    torque = _math.emit_cross(cx, arm, force)
    cx.issue('add', torque, torque, pair.cols(3, 3))
    spin = _math.emit_mat_vec(cx, inertia, torque)
    cx.issue('add', spin, spin, fields['omega'])
    absolute = cx.binary('abs', inertia)
    mobility = cx.temp(2, 1)
    cx.issue('sum_cols', mobility, absolute)
    cx.issue('add', mobility, mobility, mass)
    zero = cx.binary('fill', mobility, 0.)
    movable = cx.binary('greater', mobility, zero)
    cx.issue('mul_rows', movable, movable, active)
    _copy_if(cx, fields['velocity'], linear, movable)
    _copy_if(cx, fields['omega'], spin, movable)
    _math._release(cx, pair, linear, torque, spin, absolute, mobility, movable, zero)


def emit(cx, model, constants):
    fields = cx.fields
    zero = cx.temp(1, 1)
    cx.issue('fill', zero, zero, 0.)
    previous = cx.binary('copy', fields['locked'])
    cx.issue('copy_if', previous, zero, fields['reset'])
    locked = cx.binary('copy', fields['lock'])
    valid = cx.binary('copy', fields['valid'])
    cx.issue('mul', locked, locked, valid)
    cx.release(valid)
    held = cx.binary('mul', locked, previous)
    captured = cx.binary('sub', locked, held)
    released = cx.binary('sub', previous, held)
    arm, delta = _frames(cx, captured, held)
    points = cx.binary('add', fields['xpos'], arm)
    _six(cx, 'error', _difference(cx, points), _rotation_error(cx, delta), held)
    speed = _math.emit_cross(cx, fields['omega'], arm)
    cx.issue('add', speed, speed, fields['velocity'])
    _six(cx, 'relative_velocity', _difference(cx, speed), _difference(cx, fields['omega']), locked)
    _math._release(cx, points, speed, delta, previous, held, zero)
    active = _solve(cx, _response(cx, arm, locked), locked)
    _commit(cx, arm, active)
    inactive = cx.binary('lt', active, .5)
    for name, flag in (('locked', locked), ('captured', captured), ('released', released), ('no_response', inactive)):
        fields[name] = cx.temp(1, 1, nl.int32)
        cx.issue('copy', fields[name], flag)
        cx.release(flag)
    _math._release(cx, arm, active)


def build(m=None, G=1):
    cx = _conv.Context(G)
    widths = (3, 4, 3, 4, 3, 3, 9, 1, 1, 1, 1, 1, 1, 1, 3, 4)
    flags = ('lock', 'valid', 'reset', 'locked')
    for index, (name, width) in enumerate(zip(BINDING.reads, widths, strict=True)):
        dtype = nl.int32 if name in flags else nl.float32
        cx.fields[name] = cx.temp(2 if index < 8 else 1, width, dtype)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(widths) + len(outputs)

    @nki.jit
    def latch(xpos, xquat, local_pos, local_quat, velocity, omega, inv_inertia, inv_mass,
              lock, beta, dt, valid, reset, locked, ref_pos, ref_quat):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (xpos, xquat, local_pos, local_quat, velocity, omega, inv_inertia, inv_mass,
                  lock, beta, dt, valid, reset, locked, ref_pos, ref_quat)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return (result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7],
                result[8], result[9], result[10], result[11])

    types = tuple(np.int32 if name in flags else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        latch, shapes[:len(widths)], types)
