"""World-space fixed-frame projection, one independent pair per environment."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding

BINDING = Binding("maximal_fixed",
                  ("xpos", "xquat", "local_pos", "local_quat", "ref_pos", "ref_quat", "velocity", "omega",
                   "inv_inertia", "inv_mass", "beta", "dt", "valid"),
                  ("error", "relative_velocity", "response", "impulse", "velocity", "omega", "no_response"))


def _frame_product(cx, left, right):
    """Group both scalar-vector terms before the cross, as in the float32 projection."""
    left_axis, right_axis = left.cols(1, 3), right.cols(1, 3)
    dot = _math.emit_dot3(cx, left_axis, right_axis)
    scalar = cx.binary("mul", left.cols(0), right.cols(0))
    cx.issue("sub", scalar, scalar, dot)
    cx.release(dot)
    first = _math._scale(cx, left.cols(0), right_axis)
    vector = _math.emit_scale_add(cx, first, right.cols(0), left_axis)
    cx.release(first)
    cross = _math.emit_cross(cx, left_axis, right_axis)
    cx.issue("add", vector, vector, cross)
    result = _math._join(cx, scalar, vector)
    _math._release(cx, scalar, vector, cross)
    return result


def _rotation(cx, first, second, reference):
    unit = _math._normalize_quat(cx, reference)
    target = _frame_product(cx, first, unit)
    inverse = _math.emit_quat_inv(cx, target)
    delta = _frame_product(cx, second, inverse)
    _math._release(cx, unit, target, inverse)
    magnitude = cx.binary("abs", delta)
    largest = cx.binary("copy", magnitude.cols(1))
    tie = cx.binary("copy", delta.cols(1))
    for col in (2, 3):
        bigger = cx.binary("greater", magnitude.cols(col), largest)
        cx.issue("copy_if", largest, magnitude.cols(col), bigger)
        cx.issue("copy_if", tie, delta.cols(col), bigger)
        cx.release(bigger)
    sign = cx.select(magnitude.cols(0), delta.cols(0), tie)
    flip = cx.binary("lt", sign, 0.)
    axis, length = emit_normalize3(cx, delta.cols(1, 3))
    angle = emit_atan2(cx, length, magnitude.cols(0))
    scale = cx.binary("scale", angle, -2.)
    cx.issue("scale", angle, angle, 2.)
    cx.issue("copy_if", angle, scale, flip)
    result = _math._scale(cx, angle, axis)
    _math._release(cx, delta, magnitude, largest, tie, sign, flip, axis, length, angle, scale)
    return result


def _response(cx, arms, inertia, mass):
    blocks = []
    for side, arm in enumerate(arms):
        tensor = inertia.cols(9 * side, 9)
        skew = cx.temp(1, 9)
        cx.issue("fill", skew, skew, 0.)
        for axis in range(3):
            head, tail = (axis + 1) % 3, (axis + 2) % 3
            cx.issue("neg", skew.cols(3 * head + tail), arm.cols(axis))
            cx.issue("copy", skew.cols(3 * tail + head), arm.cols(axis))
        coupling = _math.emit_mat_mat(cx, skew, tensor)
        cx.issue("neg", coupling, coupling)
        blocks.append((_math.emit_mat_mat(cx, coupling, skew), coupling))
        cx.release(skew)
    linear, cross = blocks[0]
    for dst, other in zip(blocks[0], blocks[1], strict=True):
        cx.issue("add", dst, dst, other)
        cx.release(other)
    total = cx.binary("add", mass.cols(0), mass.cols(1))
    angular = cx.binary("add", inertia.cols(0, 9), inertia.cols(9, 9))
    transposed = _math.emit_mat_t(cx, cross)
    response = cx.temp(1, 36)
    for row in range(3):
        diagonal = linear.cols(row * 4)
        cx.issue("add", diagonal, diagonal, total)
        for offset, block in ((0, linear), (3, cross), (18, transposed), (21, angular)):
            cx.issue("copy", response.cols(6 * row + offset, 3), block.cols(3 * row, 3))
    _math._release(cx, total, linear, cross, transposed, angular)
    return response


def _factor(cx, response, valid):
    """Stop each lower-triangle update at the first rejected Schur pivot."""
    negative = cx.binary("abs", response)
    cx.issue("neg", negative, negative)
    cutoff = cx.temp(1, 1)
    cx.issue("min_cols", cutoff, negative)
    cx.issue("scale", cutoff, cutoff, -6. * float(np.finfo(np.float32).eps))
    cx.release(negative)
    one = cx.binary("fill", cutoff, 1.)
    active = cx.select(valid, one, 0.)
    lower = cx.binary("copy", response)
    inverse = cx.temp(1, 6)
    for col in range(6):
        pivot = lower.cols(7 * col)
        passed = cx.binary("greater", pivot, cutoff)
        cx.issue("mul", active, active, passed)
        safe = cx.select(active, pivot, 1.)
        scale = emit_rsqrt(cx, safe)
        cx.issue("copy", inverse.cols(col), scale)
        _math._release(cx, passed, safe, scale)
        for row in range(col + 1, 6):
            entry = lower.cols(6 * row + col)
            value = cx.select(active, entry, 0.)
            cx.issue("mul", entry, value, inverse.cols(col))
            cx.release(value)
            for inner in range(col + 1, row + 1):
                _math._subtract_product(cx, lower.cols(6 * row + inner), entry, lower.cols(6 * inner + col))
    _math._release(cx, cutoff, one)
    return lower, inverse, active


def _commit(cx, arms, mass, inertia, velocity, omega, impulse, active):
    updated = cx.binary("copy", velocity)
    spin = cx.binary("copy", omega)
    opposite = cx.binary("neg", impulse)
    for side, pair in enumerate((opposite, impulse)):
        tensor = inertia.cols(9 * side, 9)
        weight = mass.cols(side)
        mobile = cx.binary("mask_bits", weight, 0x7fffffff)
        bits = cx.binary("mask_bits", tensor, 0x7fffffff)
        for col in range(9):
            cx.issue("copy_if", mobile, active, bits.cols(col))
        write = cx.select(active, mobile, 0.)
        offset = 3 * side
        speed = _math.emit_scale_add(cx, velocity.cols(offset, 3), weight, pair.cols(0, 3))
        torque = _math.emit_cross(cx, arms[side], pair.cols(0, 3))
        cx.issue("add", torque, torque, pair.cols(3, 3))
        angular = _math.emit_mat_vec(cx, tensor, torque)
        cx.issue("add", angular, angular, omega.cols(offset, 3))
        for col in range(3):
            cx.issue("copy_if", updated.cols(offset + col), speed.cols(col), write)
            cx.issue("copy_if", spin.cols(offset + col), angular.cols(col), write)
        _math._release(cx, mobile, bits, write, speed, torque, angular)
    cx.release(opposite)
    return updated, spin


def emit(cx, xpos, xquat, local_pos, local_quat, ref_pos, ref_quat, velocity, omega, inv_inertia, inv_mass,
         beta, dt, valid):
    frames, arms, points, speeds = [], [], [], []
    for side in range(2):
        quat = xquat.cols(4 * side, 4)
        frame = _frame_product(cx, quat, local_quat.cols(4 * side, 4))
        frames.append(frame)
        offset = 3 * side
        arm = _math.emit_rotate(cx, local_pos.cols(offset, 3), quat)
        if side == 0:
            shift = _math.emit_rotate(cx, ref_pos, frame)
            cx.issue("add", arm, arm, shift)
            cx.release(shift)
        arms.append(arm)
        points.append(cx.binary("add", xpos.cols(offset, 3), arm))
        speed = _math.emit_cross(cx, omega.cols(offset, 3), arm)
        cx.issue("add", speed, speed, velocity.cols(offset, 3))
        speeds.append(speed)
    rotation = _rotation(cx, *frames, ref_quat)
    translation = cx.binary("sub", points[1], points[0])
    error = _math._join(cx, translation, rotation)
    linear = cx.binary("sub", speeds[1], speeds[0])
    angular = cx.binary("sub", omega.cols(3, 3), omega.cols(0, 3))
    relative = _math._join(cx, linear, angular)
    _math._release(cx, *frames, *points, *speeds, rotation, translation, linear, angular)
    response = _response(cx, arms, inv_inertia, inv_mass)
    lower, inverse, active = _factor(cx, response, valid)
    gain = emit_recip_or(cx, dt, active, 0., steps=2)
    cx.issue("mul", gain, gain, beta)
    rhs = _math.emit_scale_add(cx, relative, gain, error)
    cx.issue("neg", rhs, rhs)
    zero = cx.binary("fill", gain, 0.)
    inactive = cx.select(active, zero, 1.)
    for col in range(6):
        cx.issue("copy_if", rhs.cols(col), zero, inactive)
    impulse = _math.emit_solve6(cx, lower, inverse, rhs)
    _math._release(cx, gain, lower, inverse, rhs, zero)
    updated, spin = _commit(cx, arms, inv_mass, inv_inertia, velocity, omega, impulse, active)
    flag = cx.temp(1, 1, nl.int32)
    cx.issue("copy", flag, inactive)
    _math._release(cx, *arms, active, inactive)
    return error, relative, response, impulse, updated, spin, flag


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    inputs = [cx.temp(1, width) for width in (6, 8, 6, 8, 3, 4, 6, 6, 18, 2, 1, 1)]
    inputs.append(cx.temp(1, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, local_pos, local_quat, ref_pos, ref_quat, velocity, omega, inv_inertia, inv_mass,
               beta, dt, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (xpos, xquat, local_pos, local_quat, ref_pos, ref_quat, velocity, omega, inv_inertia, inv_mass,
                   beta, dt, valid)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 12 + (np.int32,))
