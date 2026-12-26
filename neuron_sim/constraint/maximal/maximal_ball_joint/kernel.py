"""Resident, two-ended ball joint projection. Lower with _chol.execute_ops."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding(
    'maximal_ball_joint',
    ('xpos', 'xquat', 'local_anchor', 'velocity', 'omega', 'inv_inertia', 'inv_mass', 'beta', 'dt', 'valid'),
    ('anchors', 'error', 'relative_velocity', 'response', 'impulse', 'velocity', 'omega', 'no_response'),
)
INPUTS = ((2, 3), (2, 4), (2, 3), (2, 3), (2, 3), (2, 9), (2, 1), (1, 1), (1, 1), (1, 1))


def _sum_pair(cx, pair):
    return cx.binary('add', pair.rows(0, 1), pair.rows(1, 1))


def _response(cx, arm, inertia, mass):
    skew = cx.temp(2, 9)
    for axis in range(3):
        head, tail = (axis + 1) % 3, (axis + 2) % 3
        diagonal = skew.cols(4 * axis)
        cx.issue('fill', diagonal, diagonal, 0.)
        cx.issue('neg', skew.cols(3 * axis + head), arm.cols(tail))
        cx.issue('copy', skew.cols(3 * axis + tail), arm.cols(head))
    product = _math.emit_mat_mat(cx, skew, inertia)
    transpose = _math.emit_mat_t(cx, skew)
    cx.release(skew)
    angular = _math.emit_mat_mat(cx, product, transpose)
    cx.release(product)
    cx.release(transpose)
    translation = _sum_pair(cx, mass)
    response = cx.temp(3, 3)
    for axis in range(3):
        row = response.rows(axis, 1)
        pair = angular.cols(axis * 3, 3)
        cx.issue('add', row, pair.rows(0, 1), pair.rows(1, 1))
        cx.issue('add', row.cols(axis), row.cols(axis), translation)
    cx.release(angular)

    magnitude = cx.binary('abs', inertia)
    cx.issue('neg', magnitude, magnitude)
    largest = cx.temp(2, 1)
    cx.issue('min_cols', largest, magnitude)
    cx.release(magnitude)
    squared = _math.emit_dot3(cx, arm, arm)
    cx.issue('mul', squared, squared, largest)
    cx.release(largest)
    scale = _sum_pair(cx, squared)
    cx.release(squared)
    cx.issue('sub', scale, translation, scale)
    cx.release(translation)
    return response, scale


def _factor(cx, response, scale, valid):
    nonpositive = cx.binary('le', scale, 0.)
    one = cx.binary('fill', scale, 1.)
    cx.issue('copy_if', scale, one, nonpositive)
    cx.release(nonpositive)
    reciprocal = emit_recip(cx, scale)
    work = cx.temp(3, 3)
    for axis in range(3):
        row = work.rows(axis, 1)
        for col in range(3):
            cx.issue('mul', row.cols(col), response.rows(axis, 1).cols(col), reciprocal)
        cx.issue('offset', row.cols(axis), row.cols(axis), -3. * 2.**-23)
    cx.release(reciprocal)
    inverse, inactive = _chol.emit_factor(cx, work)
    cx.release(inverse)
    disabled = cx.binary('le', valid, 0.)
    cx.issue('copy_if', inactive, one, disabled)
    cx.release(disabled)
    zero = cx.binary('fill', scale, 0.)
    cx.issue('copy', work, response)
    for axis in range(3):
        for col in range(3):
            cx.issue('copy_if', work.rows(axis, 1).cols(col), one if axis == col else zero, inactive)
    cx.release(zero)
    inverse, failed = _chol.emit_factor(cx, work)
    cx.issue('copy_if', inactive, one, failed)
    cx.release(failed)
    cx.release(one)
    return work, inverse, inactive


def _solve(cx, lower, inverse, inactive, relative, error, beta, dt):
    safe = cx.binary('fill', dt, 1.)
    active = cx.binary('le', inactive, 0.)
    cx.issue('copy_if', safe, dt, active)
    gain = emit_recip(cx, safe)
    cx.release(safe)
    cx.issue('mul', gain, gain, beta)
    bias = _math.emit_scale_add(cx, relative, gain, error)
    cx.release(gain)
    cx.issue('neg', bias, bias)
    rhs = cx.temp(3, 1)
    cx.issue('fill', rhs, rhs, 0.)
    for axis in range(3):
        cx.issue('copy_if', rhs.rows(axis, 1), bias.cols(axis), active)
    cx.release(bias)
    _chol.emit_solve(cx, lower, inverse, rhs)
    impulse = cx.temp(1, 3)
    cx.issue('fill', impulse, impulse, 0.)
    for axis in range(3):
        cx.issue('copy_if', impulse.cols(axis), rhs.rows(axis, 1), active)
    cx.release(rhs)
    cx.release(active)
    return impulse


def emit(cx, xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, beta, dt, valid):
    """Borrow INPUTS tiles; return eight owned tiles, including a float32 0/1 mask."""
    arm = _math.emit_rotate(cx, local_anchor, xquat)
    anchors = cx.binary('add', xpos, arm)
    error = cx.binary('sub', anchors.rows(1, 1), anchors.rows(0, 1))
    point = _math.emit_cross(cx, omega, arm)
    cx.issue('add', point, point, velocity)
    relative = cx.binary('sub', point.rows(1, 1), point.rows(0, 1))
    cx.release(point)
    response, scale = _response(cx, arm, inv_inertia, inv_mass)
    lower, inverse, inactive = _factor(cx, response, scale, valid)
    cx.release(scale)
    impulse = _solve(cx, lower, inverse, inactive, relative, error, beta, dt)
    cx.release(lower)
    cx.release(inverse)
    pair = cx.temp(2, 3)
    cx.issue('neg', pair.rows(0, 1), impulse)
    cx.issue('copy', pair.rows(1, 1), impulse)
    updated = _math.emit_scale_add(cx, velocity, inv_mass, pair)
    torque = _math.emit_cross(cx, arm, pair)
    cx.release(pair)
    cx.release(arm)
    spin = _math.emit_mat_vec(cx, inv_inertia, torque)
    cx.release(torque)
    cx.issue('add', spin, omega, spin)
    for body in range(2):
        for axis in range(3):
            for result, original in ((updated, velocity), (spin, omega)):
                cx.issue('copy_if', result.rows(body, 1).cols(axis), original.rows(body, 1).cols(axis), inactive)
    return anchors, error, relative, response, impulse, updated, spin, inactive


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    inputs = tuple(cx.temp(*shape) for shape in INPUTS)
    indices = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(indices)

    @nki.jit
    def kernel(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, beta, dt, valid):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        args = (xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, beta, dt, valid)
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, ops)
        outputs = []
        for index in indices:
            dtype = nl.int32 if index == indices[-1] else nl.float32
            dest = nl.ndarray(shapes[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            outputs.append(dest)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], ('float32',) * 9 + ('int32',))
