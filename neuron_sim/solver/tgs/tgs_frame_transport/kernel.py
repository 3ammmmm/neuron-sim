"""One moving-contact substep for independent pairs in stable slots."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.tgs.tgs_tangent_response import kernel as tgs_tangent_response
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_cross, emit_dot3, emit_scale_add
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_sincos
from neuron_sim.types import Binding


class FrameHistory(NamedTuple):
    valid: np.ndarray
    frame: np.ndarray
    impulse: np.ndarray
    offset: np.ndarray


class FrameStep(NamedTuple):
    arm: np.ndarray
    carried: np.ndarray
    old_impulse: np.ndarray
    old_offset: np.ndarray
    slip: np.ndarray
    delta: np.ndarray
    linear: np.ndarray
    angular: np.ndarray
    sliding: np.ndarray
    history: FrameHistory


BINDING = Binding(
    'tgs_frame_transport',
    ('normal', 'anchor', 'xquat', 'linear', 'angular', 'inv_mass', 'inv_inertia', 'normal_impulse',
     'friction', 'timestep', 'valid', 'history_valid', 'frame', 'impulse', 'offset', 'twist'),
    (*FrameStep._fields[:-1], 'history_valid', 'frame', 'impulse', 'offset'),
)
_WIDTHS = (3, 6, 8, 6, 6, 2, 18, 1, 1, 1, 1, 1, 9, 3, 3, 1)
_TAILS = ((2, 3), (), (3,), (3,), (3,), (3,), (2, 3), (2, 3), (), (), (3, 3), (3,), (3,))


def _flag(cx, valid, predicate):
    result = cx.temp(*valid.shape, nl.int32)
    cx.issue('fill', result, result, 0)
    cx.issue('copy_if', result, valid, predicate)
    return result


def _choose(cx, predicate, value, fallback=None):
    result = cx.binary('fill', value, 0.) if fallback is None else cx.binary('copy', fallback)
    for col in range(value.shape[1]):
        cx.issue('copy_if', result.cols(col), value.cols(col), predicate)
    return result


def _unit(cx, vector, valid, cutoff=0.):
    square = emit_dot3(cx, vector, vector)
    threshold = cx.binary('fill', square, cutoff ** 2)
    above = cx.binary('greater', square, threshold)
    active = _flag(cx, valid, above)
    safe = cx.select(active, square, 1.)
    inverse = emit_rsqrt(cx, safe)
    result = _scale(cx, inverse, vector)
    _release(cx, square, threshold, above, safe, inverse)
    return result, active


def _plane(cx, vector, normal, factor=-1.):
    projection = emit_dot3(cx, vector, normal)
    cx.issue('scale', projection, projection, factor)
    result = emit_scale_add(cx, vector, projection, normal)
    cx.release(projection)
    return result


def _basis(cx, normal, active, previous, history_valid, twist):
    magnitude = cx.binary('abs', normal)
    first, second, third = (magnitude.cols(col) for col in range(3))
    prefer_y = cx.binary('greater', first, second)
    smaller = cx.select(prefer_y, second, first)
    prefer_z = cx.binary('greater', smaller, third)
    zero = cx.binary('fill', first, 0.)
    axis = cx.temp(*normal.shape)
    cx.issue('fill', axis.cols(0), first, 1.)
    cx.issue('copy_if', axis.cols(0), zero, prefer_y)
    cx.issue('copy', axis.cols(1), prefer_y)
    for col in range(2):
        cx.issue('copy_if', axis.cols(col), zero, prefer_z)
    cx.issue('copy', axis.cols(2), prefer_z)
    _release(cx, magnitude, prefer_y, smaller, prefer_z, zero)

    available = _flag(cx, active, history_valid)
    bisector = cx.binary('add', previous.cols(0, 3), normal)
    mid, carried = _unit(cx, bisector, available, 2.**-19)
    transported = _plane(cx, previous.cols(3, 3), mid, -2.)
    start = _choose(cx, carried, transported, axis)
    projected = _plane(cx, start, normal)
    tangent, nonzero = _unit(cx, projected, active)
    _release(cx, available, bisector, mid, transported, start, axis, projected, nonzero)

    angle = cx.select(carried, twist, 0.)
    sine, cosine = emit_sincos(cx, angle)
    perpendicular = emit_cross(cx, normal, tangent)
    base = _scale(cx, cosine, tangent)
    rotated = emit_scale_add(cx, base, sine, perpendicular)
    other = emit_cross(cx, normal, rotated)
    frame = _join(cx, normal, rotated, other)
    _release(cx, angle, sine, cosine, perpendicular, base, rotated, other, tangent)
    return frame, carried


def _coordinates(cx, axes, vector):
    parts = [emit_dot3(cx, axes.cols(col, 3), vector) for col in (0, 3)]
    result = _join(cx, *parts)
    _release(cx, *parts)
    return result


def _world(cx, axes, components):
    base = _scale(cx, components.cols(0), axes.cols(0, 3))
    result = emit_scale_add(cx, base, components.cols(1), axes.cols(3, 3))
    cx.release(base)
    return result


def _disk(cx, trial, radius, live):
    magnitude = cx.binary('abs', trial)
    first, second = magnitude.cols(0), magnitude.cols(1)
    larger = cx.binary('greater', first, second)
    peak = cx.select(larger, first, second)
    safe = cx.select(peak, peak, 1.)
    inverse = emit_recip(cx, safe)
    scaled = _scale(cx, inverse, trial)
    square = cx.binary('mul', scaled, scaled)
    total = cx.binary('add', square.cols(0), square.cols(1))
    norm = cx.select(peak, total, 1.)
    inv_length = emit_rsqrt(cx, norm)
    length = cx.binary('mul', total, inv_length)
    cx.issue('mul', length, length, peak)
    clipped = cx.binary('greater', length, radius)
    cx.issue('mul', inv_length, inv_length, radius)
    bounded = _scale(cx, inv_length, scaled)
    selected = _choose(cx, clipped, bounded, trial)
    positive = _flag(cx, live, radius)
    impulse = _choose(cx, positive, selected)
    sliding = cx.temp(*live.shape, nl.int32)
    cx.issue('copy', sliding, live)
    zero = cx.temp(*live.shape, nl.int32)
    cx.issue('fill', zero, zero, 0)
    cx.issue('copy_if', sliding, zero, positive)
    cx.issue('copy_if', sliding, live, clipped)
    _release(cx, magnitude, larger, peak, safe, inverse, scaled, square, total, norm, inv_length,
             length, clipped, bounded, selected, positive, zero)
    return impulse, sliding


def _solve(cx, axes, velocity, matrix, determinant, old, old_offset, radius, duration, live):
    speed = _coordinates(cx, axes, velocity)
    displacement = _coordinates(cx, axes, old_offset)
    advance = _scale(cx, duration, speed)
    cx.issue('add', displacement, displacement, advance)
    inverse = emit_recip(cx, duration)
    cx.issue('neg', inverse, inverse)
    residual = _scale(cx, inverse, displacement)
    cx.issue('sub', residual, residual, speed)
    safe = cx.select(live, determinant, 1.)
    reciprocal = emit_recip(cx, safe)
    trial = cx.temp(*old.shape)
    for col, diagonal in enumerate((3, 0)):
        target = trial.cols(col)
        cx.issue('mul', target, matrix.cols(diagonal), residual.cols(col))
        cross = cx.binary('mul', matrix.cols(1), residual.cols(1 - col))
        cx.issue('sub', target, target, cross)
        cx.issue('mul', target, target, reciprocal)
        cx.release(cross)
    cx.issue('add', trial, trial, old)
    _release(cx, speed, advance, inverse, residual, safe, reciprocal)
    impulse, sliding = _disk(cx, trial, radius, live)
    zero = cx.binary('fill', displacement, 0.)
    retained = _choose(cx, sliding, zero, displacement)
    delta = cx.binary('sub', impulse, old)
    result = _world(cx, axes, delta), sliding, _world(cx, axes, impulse), _world(cx, axes, retained)
    _release(cx, trial, zero, displacement, retained, delta, impulse)
    return result


def _apply(cx, linear, angular, mass, inertia, arm, delta, live):
    outputs = [cx.binary('copy', source) for source in (linear, angular)]
    for side in range(2):
        start = 3 * side
        torque = emit_cross(cx, arm.cols(start, 3), delta)
        spin = _math.emit_mat_vec(cx, inertia.cols(9 * side, 9), torque)
        shift = _scale(cx, mass.cols(side), delta)
        for output, change in zip(outputs, (shift, spin), strict=True):
            target = output.cols(start, 3)
            updated = cx.binary('add' if side else 'sub', target, change)
            bits = cx.binary('mask_bits', change, 0x7fffffff)
            for col in range(3):
                enabled = _flag(cx, live, bits.cols(col))
                cx.issue('copy_if', target.cols(col), updated.cols(col), enabled)
                cx.release(enabled)
            _release(cx, updated, bits)
        _release(cx, torque, spin, shift)
    return outputs


def emit(cx, normal, anchor, xquat, linear, angular, inv_mass, inv_inertia, normal_impulse, friction,
         timestep, valid, history_valid, frame, impulse, offset, twist):
    """Borrow BINDING inputs and return owned SBUF tiles in write order."""
    raw = _choose(cx, valid, normal)
    direction, active = _unit(cx, raw, valid)
    cx.release(raw)
    basis, continuous = _basis(cx, direction, active, frame, history_valid, twist)
    points = []
    arm = cx.temp(*anchor.shape)
    for side in range(2):
        start = 3 * side
        rotated = _math.emit_rotate(cx, anchor.cols(start, 3), xquat.cols(4 * side, 4))
        lever = _choose(cx, active, rotated)
        cx.issue('copy', arm.cols(start, 3), lever)
        point = emit_cross(cx, angular.cols(start, 3), lever)
        cx.issue('add', point, point, linear.cols(start, 3))
        points.append(point)
        _release(cx, rotated, lever)
    matrix, mobile = tgs_tangent_response.emit(cx, inv_mass, inv_inertia, arm, basis.cols(3, 6), active)
    determinant = cx.binary('mul', matrix.cols(0), matrix.cols(3))
    square = cx.binary('mul', matrix.cols(1), matrix.cols(1))
    cx.issue('sub', determinant, determinant, square)
    zero = cx.binary('fill', square, 0.)
    first = cx.binary('greater', matrix.cols(0), zero)
    second = cx.binary('greater', determinant, zero)
    cx.issue('mul', first, first, second)
    live = _flag(cx, mobile, first)
    carried = _flag(cx, live, continuous)
    current = _choose(cx, live, basis)
    _release(cx, active, mobile, square, zero, first, second, continuous, basis)
    axes = current.cols(3, 6)
    previous = _choose(cx, carried, frame.cols(3, 6))
    transported = []
    for source in (impulse, offset):
        components = _coordinates(cx, previous, source)
        transported.append(_choose(cx, carried, components))
        cx.release(components)
    old, displacement = transported
    old_impulse = _world(cx, axes, old)
    old_offset = _world(cx, axes, displacement)
    relative = cx.binary('sub', points[1], points[0])
    velocity = _choose(cx, live, relative)
    slip = _plane(cx, velocity, direction)
    _release(cx, *points, previous, displacement, relative, direction)
    budget = cx.binary('mul', normal_impulse, friction)
    radius = cx.select(live, budget, 0.)
    delta, sliding, updated, retained = _solve(cx, axes, velocity, matrix, determinant, old, old_offset,
                                              radius, timestep, live)
    _release(cx, velocity, matrix, determinant, old, budget, radius)
    motion = _apply(cx, linear, angular, inv_mass, inv_inertia, arm, delta, live)
    return arm, carried, old_impulse, old_offset, slip, delta, *motion, sliding, live, current, updated, retained


def build(m=None, G=1, *, nslot=1):
    if type(nslot) is not int or nslot < 1:
        raise ValueError('expected a positive fixed slot count')
    if m is not None:
        return m.cache((__name__, G, nslot), lambda: build(G=G, nslot=nslot))
    cx = _conv.Context(G)
    types = tuple(np.int32 if name in ('valid', 'history_valid') else np.float32 for name in BINDING.reads)
    inputs = [cx.temp(nslot, width, nl.int32 if dtype == np.int32 else nl.float32)
              for width, dtype in zip(_WIDTHS, types, strict=True)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(normal, anchor, xquat, linear, angular, inv_mass, inv_inertia, normal_impulse, friction,
               timestep, valid, history_valid, frame, impulse, offset, twist):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (normal, anchor, xquat, linear, angular, inv_mass, inv_inertia, normal_impulse, friction,
                   timestep, valid, history_valid, frame, impulse, offset, twist)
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
                        kernel, shapes[:len(inputs)], types)


def _inputs(normal, anchor, xquat, linear, angular, inv_mass, inv_inertia, normal_impulse, friction, timestep,
            valid, history=None, twist=0):
    shape = valid.shape
    duration = np.asarray(timestep, np.float32)
    if duration.ndim or not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if history is None:
        history = FrameHistory(np.zeros(shape, bool), np.zeros((*shape, 3, 3), np.float32),
                               np.zeros_like(normal), np.zeros_like(normal))
    fields = normal, anchor, xquat, linear, angular, inv_mass, inv_inertia
    if any(field.dtype != np.float32 for field in (*fields, *history[1:])):
        raise TypeError('expected float32 contact state')
    scalars = [np.broadcast_to(np.asarray(value, np.float32), shape)
               for value in (normal_impulse, friction, duration, twist)]
    args = (*fields, *scalars[:3], valid, *history, scalars[3])
    return SimpleNamespace(nenv=shape[0], **dict(zip(BINDING.reads, args, strict=True)))


def _unpack(batches, shape):
    values = []
    for index, tail in enumerate(_TAILS):
        dtype = bool if not tail else np.float32
        if batches:
            array = np.concatenate([batch[index] for batch in batches]).reshape(-1, shape[1], *tail)
            values.append(array[:shape[0]].astype(dtype, copy=False))
        else:
            values.append(np.empty((*shape, *tail), dtype))
    return FrameStep(*values[:-4], FrameHistory(*values[-4:]))


def tgs_frame_transport(normal, anchor, xquat, linear, angular, inv_mass, inv_inertia, normal_impulse,
                        friction, timestep, valid, history=None, twist=0, *, G=1):
    """Simulate one substep; feed back both velocities and the whole history."""
    data = _inputs(normal, anchor, xquat, linear, angular, inv_mass, inv_inertia, normal_impulse, friction,
                   timestep, valid, history, twist)
    batches = []
    if valid.size:
        kernel = build(G=G, nslot=valid.shape[1])
        batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return _unpack(batches, valid.shape)
