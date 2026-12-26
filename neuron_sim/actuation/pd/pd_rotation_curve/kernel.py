"""Resident cubic rotation trajectory and coupled implicit ball drive."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.vector_math.kernel import _release, _scale
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "pd_rotation_curve",
    ("inertia", "qpos", "qvel", "time", "start_time", "end_time", "start_qpos", "end_qpos", "start_qvel",
     "end_qvel", "kp", "kd", "timestep", "force_min", "force_max", "enabled", "qfrc_applied"),
    ("target_qpos", "target_qvel", "rotation_error", "unlimited_force", "actuator_force", "qacc", "valid"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)
RotationResult = namedtuple("RotationResult", BINDING.writes)


def _shape(name):
    if name == "inertia":
        return 3, 3
    if name in ("time", "start_time", "end_time", "timestep"):
        return 1, 1
    return 1, 4 if name.endswith("qpos") else 3


def _pivot(cx, vector):
    magnitudes = cx.binary("abs", vector)
    best = cx.binary("copy", magnitudes.cols(0))
    value = cx.binary("copy", vector.cols(0))
    for col in range(1, vector.shape[1]):
        replace = cx.binary("greater", magnitudes.cols(col), best)
        cx.issue("copy_if", best, magnitudes.cols(col), replace)
        cx.issue("copy_if", value, vector.cols(col), replace)
        cx.release(replace)
    _release(cx, magnitudes, best)
    return value


def _overwrite(cx, dest, source, mask):
    for col in range(dest.shape[1]):
        cx.issue("copy_if", dest.cols(col), source.cols(col), mask)


def _orient(cx, vector, key):
    negative = cx.binary("lt", key, 0.)
    result = cx.binary("copy", vector)
    opposite = cx.binary("neg", vector)
    _overwrite(cx, result, opposite, negative)
    _release(cx, opposite, negative)
    return result


def _log(cx, current, target):
    inverse = _math.emit_quat_inv(cx, current)
    relative = _math.emit_quat_mul(cx, inverse, target)
    cx.release(inverse)
    vector = relative.cols(1, 3)
    scalar = cx.binary("abs", relative.cols(0))
    half_turn = cx.binary("le", scalar, 0.)
    pivot = _pivot(cx, vector)
    key = cx.select(half_turn, pivot, relative.cols(0))
    axis, length = emit_normalize3(cx, vector)
    angle = emit_atan2(cx, length, scalar)
    cx.issue("scale", angle, angle, 2.)
    signed = _orient(cx, angle, key)
    result = _scale(cx, signed, axis)
    _release(cx, relative, scalar, half_turn, pivot, axis, length, angle, signed)
    return result, key


def _exponents(cx, duration, phase, rest, delta):
    first = cx.binary("mul", duration, phase)
    square = cx.binary("mul", rest, rest)
    cx.issue("mul", first, first, square)
    cx.issue("mul", square, phase, phase)
    middle = cx.binary("scale", rest, 2.)
    cx.issue("offset", middle, middle, 1.)
    cx.issue("mul", middle, middle, square)
    last = cx.binary("neg", duration)
    cx.issue("mul", last, last, square)
    cx.issue("mul", last, last, rest)
    vectors = cx.temp(3, 3)
    for row, (weight, vector) in enumerate(((first, cx.fields["start_qvel"]), (middle, delta),
                                            (last, cx.fields["end_qvel"]))):
        for col in range(3):
            cx.issue("mul", vectors.rows(row, 1).cols(col), weight, vector.cols(col))
    _release(cx, first, square, middle, last)
    axes, angles = emit_normalize3(cx, vectors)
    rotations = _math.emit_axis_angle_to_quat(cx, axes, angles)
    _release(cx, axes, angles, vectors)
    return rotations


def _spin(cx, phase, rest, rate, delta, middle, last):
    triple = cx.binary("scale", phase, 3.)
    left = cx.binary("neg", triple)
    cx.issue("offset", left, left, 1.)
    cx.issue("mul", left, left, rest)
    spin = _scale(cx, left, cx.fields["start_qvel"])
    center = cx.binary("scale", phase, 6.)
    cx.issue("mul", center, center, rest)
    cx.issue("mul", center, center, rate)
    right = cx.binary("offset", triple, -2.)
    cx.issue("mul", right, right, phase)
    for rotation, weight, vector in ((middle, center, delta), (last, right, cx.fields["end_qvel"])):
        inverse = _math.emit_quat_inv(cx, rotation)
        rotated = _math.emit_rotate(cx, spin, inverse)
        _release(cx, spin, inverse)
        spin = _math.emit_scale_add(cx, rotated, weight, vector)
        cx.release(rotated)
    _release(cx, triple, left, center, right)
    return spin


def _sample(cx):
    fields = cx.fields
    time, begin, end = (fields[name] for name in ("time", "start_time", "end_time"))
    target, spin = fields["target_qpos"], fields["target_qvel"]
    duration = cx.binary("sub", end, begin)
    rate = emit_recip(cx, duration)
    phase = cx.binary("sub", time, begin)
    cx.issue("mul", phase, phase, rate)
    past_start = cx.binary("greater", time, begin)
    before_end = cx.binary("greater", end, time)
    clipped = cx.select(past_start, phase, 0.)
    fraction = cx.select(before_end, clipped, 1.)
    at_start = cx.binary("le", past_start, 0.)
    at_end = cx.binary("le", before_end, 0.)
    _release(cx, past_start, before_end)
    rest = cx.binary("neg", fraction)
    cx.issue("offset", rest, rest, 1.)
    pivot = _pivot(cx, fields["start_qpos"])
    start = _orient(cx, fields["start_qpos"], pivot)
    delta, key = _log(cx, start, fields["end_qpos"])
    aligned = _orient(cx, fields["end_qpos"], key)
    _release(cx, pivot, key, phase, clipped)
    rotations = _exponents(cx, duration, fraction, rest, delta)
    first, middle, last = (rotations.rows(row, 1) for row in range(3))
    left = _math.emit_quat_mul(cx, start, first)
    right = _math.emit_quat_mul(cx, middle, last)
    product = _math.emit_quat_mul(cx, left, right)
    unit = _math._normalize_quat(cx, product)
    cx.issue("copy", target, unit)
    _overwrite(cx, target, start, at_start)
    _overwrite(cx, target, aligned, at_end)
    _release(cx, start, aligned, left, right, product, unit)
    velocity = _spin(cx, fraction, rest, rate, delta, middle, last)
    _release(cx, rotations, duration, rate, fraction, rest, delta)
    cx.issue("copy", spin, velocity)
    _overwrite(cx, spin, fields["start_qvel"], at_start)
    _overwrite(cx, spin, fields["end_qvel"], at_end)
    before = cx.binary("greater", begin, time)
    after = cx.binary("greater", time, end)
    outside = cx.binary("add", before, after)
    cx.issue("fill", velocity, velocity, 0.)
    _overwrite(cx, spin, velocity, outside)
    _release(cx, velocity, before, after, outside, at_start, at_end)


def _solve(cx, rhs, diagonal=None):
    lower = cx.binary("copy", cx.fields["inertia"])
    column = cx.temp(3, 1)
    for axis in range(3):
        if diagonal is not None:
            pivot = lower.rows(axis, 1).cols(axis)
            cx.issue("add", pivot, pivot, diagonal.cols(axis))
        cx.issue("copy", column.rows(axis, 1), rhs.cols(axis))
    inverse, failed = _chol.emit_factor(cx, lower)
    _chol.emit_solve(cx, lower, inverse, column)
    for axis in range(3):
        cx.issue("copy", rhs.cols(axis), column.rows(axis, 1))
    _release(cx, lower, inverse, failed, column)


def emit(cx, model, constants):
    fields = cx.fields
    target, spin, error, raw, torque, qacc, valid = (fields[name] for name in BINDING.writes)
    _sample(cx)
    current = fields["qpos"]
    mag = cx.binary("abs", current)
    finite = cx.binary("lt", mag, float("inf"))
    ok = cx.temp(1, 1)
    cx.issue("min_cols", ok, finite)
    maximum = _pivot(cx, current)
    cx.issue("abs", maximum, maximum)
    zero = cx.binary("fill", maximum, 0.)
    nonzero = cx.binary("greater", maximum, zero)
    cx.release(zero)
    cx.issue("mul", ok, ok, nonzero)
    mask = _scale(cx, ok, fields["enabled"])
    cx.issue("copy", valid, mask)
    safe = cx.binary("fill", current, 0.)
    _overwrite(cx, safe, current, ok)
    difference, key = _log(cx, safe, target)
    cx.issue("copy", error, difference)
    normalized = _math._normalize_quat(cx, safe)
    inverse = _math.emit_quat_inv(cx, normalized)
    world = _math.emit_rotate(cx, spin, target)
    local = _math.emit_rotate(cx, world, inverse)
    _release(cx, mag, finite, ok, maximum, nonzero, mask, safe, difference, key, normalized, inverse, world)
    dt, velocity = fields["timestep"], fields["qvel"]
    kp = cx.select(valid, fields["kp"], 0.)
    kd = cx.select(valid, fields["kd"], 0.)
    spring = _scale(cx, dt, velocity)
    cx.issue("sub", spring, error, spring)
    cx.issue("mul", spring, kp, spring)
    cx.issue("sub", local, local, velocity)
    cx.issue("mul", local, kd, local)
    cx.issue("add", raw, spring, local)
    drag = _scale(cx, dt, kp)
    cx.issue("add", drag, kd, drag)
    diagonal = _scale(cx, dt, drag)
    _release(cx, spring, local, kp, kd, drag)
    cx.issue("add", qacc, raw, fields["qfrc_applied"])
    _solve(cx, qacc, diagonal)
    cx.issue("mul", diagonal, diagonal, qacc)
    cx.issue("sub", raw, raw, diagonal)
    cx.release(diagonal)
    cx.issue("copy", torque, raw)
    for name, lower in (("force_max", False), ("force_min", True)):
        bound = fields[name]
        clip = cx.binary("greater", bound, torque) if lower else cx.binary("greater", torque, bound)
        cx.issue("copy_if", torque, bound, clip)
        cx.release(clip)
    submitted = cx.select(valid, torque, 0.)
    cx.issue("copy", torque, submitted)
    cx.release(submitted)
    cx.issue("add", qacc, torque, fields["qfrc_applied"])
    _solve(cx, qacc)


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(*_shape(name))
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, qpos, qvel, time, start_time, end_time, start_qpos, end_qpos, start_qvel, end_qvel,
               kp, kd, timestep, force_min, force_max, enabled, qfrc_applied):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        inputs = (inertia, qpos, qvel, time, start_time, end_time, start_qpos, end_qpos, start_qvel, end_qvel,
                  kp, kd, timestep, force_min, force_max, enabled, qfrc_applied)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            dtype = nl.int32 if index == outputs[-1] else nl.float32
            out = nl.ndarray(shapes[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name == "enabled" else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(dtypes)], dtypes)


def bind(inertia, qpos, qvel, time, start_time, end_time, start_qpos, end_qpos, start_qvel, end_qvel,
         kp, kd, timestep, force_min=-np.inf, force_max=np.inf, enabled=True, qfrc_applied=0):
    """Broadcast standalone inputs without computing trajectory or feedback on the host."""
    inputs = locals()
    inertia = np.asarray(inertia)
    if inertia.ndim != 3 or inertia.shape[1:] != (3, 3) or inertia.dtype != np.float32:
        raise ValueError("Expected a float32 batch of 3x3 inertia matrices")
    count = len(inertia)
    arrays = [inertia]
    for name in BINDING.reads[1:]:
        width = _shape(name)[1]
        value = np.asarray(inputs[name], bool if name == "enabled" else np.float32)
        if width == 1 and value.ndim == 1:
            value = value[:, None]
        batch = np.broadcast_to(value, (count, width))
        arrays.append(batch[:, 0] if width == 1 else batch)
    outputs = [np.empty((count, _shape(name)[1]), bool if name == "valid" else np.float32)
               for name in BINDING.writes]
    data = _Data(count, np.float32, *arrays, *outputs)
    duration = data.end_time - data.start_time
    if not (np.isfinite(duration) & (duration > 0) & np.isfinite(data.time)).all():
        raise ValueError("Expected finite time and positive finite duration")
    for pose in (data.start_qpos, data.end_qpos):
        if not np.isfinite(pose).all() or not pose.any(axis=1).all():
            raise ValueError("Expected finite nonzero endpoint quaternions")
    if (data.timestep <= 0).any() or (data.kp < 0).any() or (data.kd < 0).any():
        raise ValueError("Expected positive timestep and nonnegative gains")
    if (data.force_min > data.force_max).any():
        raise ValueError("Expected ordered force limits")
    if not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError("Expected symmetric inertia")
    return data


def step(*args, **kwargs):
    result = build().simulate(bind(*args, **kwargs))
    return RotationResult(*(getattr(result, name) for name in BINDING.writes))
