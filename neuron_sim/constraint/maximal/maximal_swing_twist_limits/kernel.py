"""Swing cone and twist interval sweeps for independent maximal-coordinate pairs."""

from collections import namedtuple
from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding

BINDING = Binding('maximal_swing_twist_limits',
                  ('xquat', 'local_frame', 'omega', 'inv_inertia', 'cone', 'limits', 'beta', 'dt', 'valid', 'impulse'),
                  ('swing', 'twist', 'degenerate', 'active', 'no_response', 'impulse', 'omega'))
SwingTwistResult = namedtuple('SwingTwistResult', BINDING.writes)


def _length(cx, first, second):
    square = cx.binary('mul', first)
    other = cx.binary('mul', second)
    cx.issue('add', square, square, other)
    cx.release(other)
    tiny = cx.binary('le', square, 2.**-42)
    one = cx.binary('fill', square, 1.)
    safe = cx.select(tiny, one, square)
    cx.release(one)
    inverse = emit_rsqrt(cx, safe)
    length = cx.binary('mul', square, inverse)
    _math._release(cx, safe, inverse, square)
    return length, tiny


def _frame_product(cx, left, right):
    """Group both linear terms before the cross for the near-antipodal twist projection."""
    result = cx.temp(1, 4)
    real, imag = result.cols(0), result.cols(1, 3)
    first, second = left.cols(1, 3), right.cols(1, 3)
    dot = _math.emit_dot3(cx, first, second)
    cx.issue('mul', real, left.cols(0), right.cols(0))
    cx.issue('sub', real, real, dot)
    cx.release(dot)
    linear = _math._scale(cx, left.cols(0), second)
    combined = _math.emit_scale_add(cx, linear, right.cols(0), first)
    cx.release(linear)
    cross = _math.emit_cross(cx, first, second)
    cx.issue('add', imag, combined, cross)
    _math._release(cx, combined, cross)
    return result


def _coordinates(cx, xquat, local_frame):
    base, end = [_frame_product(cx, xquat.cols(col, 4), local_frame.cols(col, 4)) for col in (0, 4)]
    inverse = _math.emit_quat_inv(cx, base)
    relative = _frame_product(cx, inverse, end)
    _math._release(cx, end, inverse)
    real, first, second, axial = (relative.cols(col) for col in range(4))
    transverse, aligned = _length(cx, first, second)
    projected, degenerate = _length(cx, real, axial)
    half_turn = cx.binary('fill', real, pi)
    zero = cx.binary('fill', real, 0.)
    swing = emit_atan2(cx, transverse, projected)
    cx.issue('scale', swing, swing, 2.)
    cx.issue('copy_if', swing, zero, aligned)
    cx.issue('copy_if', swing, half_turn, degenerate)
    magnitude = cx.binary('abs', real)
    negative = cx.binary('lt', real, 0.)
    flipped = cx.binary('neg', axial)
    signed = cx.select(negative, flipped, axial)
    twist = emit_atan2(cx, signed, magnitude)
    cx.issue('scale', twist, twist, 2.)
    at_pi = cx.binary('le', magnitude, 0.)
    cx.issue('copy_if', twist, half_turn, at_pi)
    cx.issue('copy_if', twist, zero, degenerate)
    _math._release(cx, magnitude, negative, flipped, signed, at_pi, half_turn)

    radial = cx.binary('mul', first, real)
    tangent = cx.binary('mul', second, real)
    product = cx.binary('mul', second, axial)
    cx.issue('sub', radial, radial, product)
    cx.issue('mul', product, first, axial)
    cx.issue('add', tangent, tangent, product)
    _math._release(cx, relative, product)
    defined = cx.binary('le', degenerate, 0.)
    cx.issue('copy_if', defined, zero, aligned)
    denominator = cx.binary('mul', transverse, projected)
    scale = emit_recip_or(cx, denominator, defined, 0.)
    local = cx.temp(1, 3)
    cx.issue('neg', scale, scale)
    cx.issue('mul', local.cols(0), radial, scale)
    cx.issue('mul', local.cols(1), tangent, scale)
    cx.issue('copy', local.cols(2), zero)
    normal = _math.emit_rotate(cx, local, base)
    _math._release(cx, transverse, aligned, scale, zero)
    cx.issue('le', defined, degenerate, 0.)
    cx.issue('mul', denominator, projected, projected)
    scale = emit_recip_or(cx, denominator, defined, 0.)
    cx.issue('mul', local.cols(0), tangent, scale)
    cx.issue('neg', radial, radial)
    cx.issue('mul', local.cols(1), radial, scale)
    cx.issue('copy', local.cols(2), defined)
    bisector = _math.emit_rotate(cx, local, base)
    _math._release(cx, base, local, radial, tangent, projected, denominator, scale, defined)
    return swing, twist, degenerate, normal, bisector


def _response(cx, inertia, axis):
    spins = [_math.emit_mat_vec(cx, inertia.cols(col, 9), axis) for col in (0, 9)]
    combined = cx.binary('add', *spins)
    diagonal = _math.emit_dot3(cx, axis, combined)
    cx.release(combined)
    return diagonal, spins


def _commit(cx, updated, spins, delta):
    change = cx.temp(1, 3)
    for side, spin in enumerate(spins):
        velocity = updated.cols(3 * side, 3)
        for col in range(3):
            cx.issue('mul', change.cols(col), spin.cols(col), delta)
        candidate = cx.binary('sub' if side == 0 else 'add', velocity, change)
        cx.issue('mask_bits', change, change, 0x7fffffff)
        cx.issue('copy_if', velocity, candidate, change)
        cx.release(candidate)
    cx.release(change)


def _sweep_row(cx, updated, axis, spins, target, mass, accumulated, upper):
    difference = cx.binary('sub', updated.cols(3, 3), updated.cols(0, 3))
    speed = _math.emit_dot3(cx, axis, difference)
    cx.release(difference)
    cx.issue('add' if upper else 'sub', speed, target, speed)
    cx.issue('mul', speed, speed, mass)
    cx.issue('add', speed, accumulated, speed)
    positive = cx.binary('ge', speed, 0.)
    current = cx.select(positive, speed, 0.)
    cx.release(positive)
    left, right = (accumulated, current) if upper else (current, accumulated)
    cx.issue('sub', speed, left, right)
    cx.issue('copy', accumulated, current)
    cx.release(current)
    _commit(cx, updated, spins, speed)
    cx.release(speed)


def emit(cx, xquat, local_frame, omega, inv_inertia, cone, limits, beta, dt, valid, impulse, *, iterations=4):
    """Borrow flattened pair tiles and return seven owned result tiles."""
    swing, twist, singular, normal, bisector = _coordinates(cx, xquat, local_frame)
    degenerate, active, no_response = (cx.temp(1, width, nl.int32) for width in (1, 3, 3))
    one = cx.temp(1, 1, nl.int32)
    cx.issue('fill', one, one, 1)
    cx.issue('fill', degenerate, degenerate, 0)
    cx.issue('copy_if', degenerate, one, singular)
    cx.issue('fill', active, active, 0)
    cx.issue('fill', no_response, no_response, 1)
    zero = cx.temp(1, 1, nl.int32)
    cx.issue('fill', zero, zero, 0)
    gain = emit_recip_or(cx, dt, valid, 0.)
    cx.issue('mul', gain, gain, beta)
    accumulated = cx.temp(1, 3)
    updated = cx.binary('copy', omega)
    responses = [_response(cx, inv_inertia, axis) for axis in (normal, bisector)]
    rows = []
    for index, (left, right) in enumerate(((swing, cone), (limits.cols(0), twist), (twist, limits.cols(1)))):
        diagonal, spins = responses[min(index, 1)]
        target = cx.binary('sub', left, right)
        reached = cx.binary('ge', target, 0.)
        cx.issue('copy_if', active.cols(index), valid, reached)
        if index:
            cx.issue('copy_if', active.cols(index), zero, singular)
        cx.issue('mul', target, gain, target)
        dead = cx.binary('le', diagonal, 0.)
        cx.issue('copy_if', no_response.cols(index), zero, valid)
        cx.issue('copy_if', no_response.cols(index), one, dead)
        enabled = cx.temp(1, 1, nl.int32)
        cx.issue('copy', enabled, active.cols(index))
        cx.issue('copy_if', enabled, zero, dead)
        mass = emit_recip_or(cx, diagonal, enabled, 0.)
        seed = impulse.cols(index)
        nonnegative = cx.binary('ge', seed, 0.)
        initial = cx.select(nonnegative, seed, 0.)
        cx.issue('fill', accumulated.cols(index), accumulated.cols(index), 0.)
        cx.issue('copy_if', accumulated.cols(index), initial, enabled)
        _math._release(cx, reached, dead, enabled, nonnegative, initial)
        rows.append((bisector if index else normal, spins, target, mass))
    _math._release(cx, singular, gain, one, zero)
    for _ in range(iterations):
        for index, row in enumerate(rows):
            _sweep_row(cx, updated, *row, accumulated.cols(index), index == 2)
    for diagonal, spins in responses:
        _math._release(cx, diagonal, *spins)
    for _, _, target, mass in rows:
        _math._release(cx, target, mass)
    _math._release(cx, normal, bisector)
    return swing, twist, degenerate, active, no_response, accumulated, updated


def build(m=None, G=1, *, iterations=4):
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative iteration count')
    if m is not None:
        return m.cache((__name__, G, iterations), lambda: build(G=G, iterations=iterations))
    cx = _conv.Context(G)
    inputs = [cx.temp(1, width) for width in (8, 8, 6, 18, 1, 2, 1, 1)]
    inputs.extend((cx.temp(1, 1, nl.int32), cx.temp(1, 3)))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations=iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(xquat, local_frame, omega, inv_inertia, cone, limits, beta, dt, valid, impulse):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (xquat, local_frame, omega, inv_inertia, cone, limits, beta, dt, valid, impulse)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * 8 + (np.int32, np.float32))


def solve(xquat, local_frame, omega, inv_inertia, cone, limits, beta, dt, valid=True,
          iterations=4, impulse=0, *, G=1):
    """Launch the float32 array interface in the NKI simulator."""
    count = len(xquat)
    for field, tail in zip((xquat, local_frame, omega, inv_inertia), ((4,), (4,), (3,), (3, 3)), strict=True):
        if field.dtype != np.float32 or field.shape != (count, 2, *tail):
            raise ValueError('expected one float32 pair per environment')
    valid = np.broadcast_to(valid, (count,))
    if valid.dtype != np.bool_:
        raise ValueError('expected boolean valid')
    cone, beta, dt = (np.broadcast_to(np.asarray(value, np.float32), (count,)) for value in (cone, beta, dt))
    limits = np.broadcast_to(np.asarray(limits, np.float32), (count, 2))
    impulse = np.broadcast_to(np.asarray(impulse, np.float32), (count, 3))
    if any(valid & ((dt <= 0) | (cone < 0) | (cone > pi) | (limits[:, 0] > limits[:, 1]))):
        raise ValueError('expected positive dt, cone in [0, pi] and ordered limits')
    values = (xquat, local_frame, omega, inv_inertia, cone, limits, beta, dt, valid, impulse)
    data = SimpleNamespace(nenv=count, **dict(zip(BINDING.reads, values, strict=True)))
    kernel = build(G=G, iterations=iterations)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    result = []
    for index, tail in enumerate(((), (), (), (3,), (3,), (3,), (2, 3))):
        dtype = bool if 2 <= index <= 4 else np.float32
        chunks = [batch[index].reshape(-1, *tail) for batch in batches]
        field = np.concatenate(chunks)[:count].astype(dtype, copy=False) if chunks else np.empty((0, *tail), dtype)
        result.append(field)
    return SwingTwistResult(*result)
