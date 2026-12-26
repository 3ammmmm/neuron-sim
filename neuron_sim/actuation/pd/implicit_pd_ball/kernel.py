"""Ball-joint implicit feedback and post-limit acceleration on resident tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "implicit_pd_ball",
    ("inertia", "qpos", "qvel", "target_qpos", "target_qvel", "kp", "kd", "qfrc_applied", "timestep",
     "force_min", "force_max", "enabled"),
    ("rotation_error", "unlimited_force", "actuator_force", "qacc", "valid"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _pivot(cx, vector):
    magnitude = cx.binary("mask_bits", vector, 0x7fffffff)
    largest = cx.binary("copy", magnitude.cols(0))
    pivot = cx.binary("copy", vector.cols(0))
    for axis in range(1, vector.shape[1]):
        replace = cx.binary("greater", magnitude.cols(axis), largest)
        cx.issue("copy_if", pivot, vector.cols(axis), replace)
        cx.issue("copy_if", largest, magnitude.cols(axis), replace)
        cx.release(replace)
    _math._release(cx, magnitude, largest)
    return pivot


def _orientation(cx, quat):
    """Scale by a common binary exponent, preserving exact half-turn cancellations."""
    exponent = cx.binary("mask_bits", quat, 0x7f800000)
    finite = cx.binary("lt", exponent, float("inf"))
    valid = cx.temp(1, 1)
    cx.issue("min_cols", valid, finite)
    pivot = _pivot(cx, quat)
    maximum = cx.binary("mask_bits", pivot, 0x7fffffff)
    positive = cx.binary("ge", maximum, 2.**-149)
    cx.issue("mul", valid, valid, positive)
    tiny = cx.binary("lt", maximum, 2.**-100)
    boost = cx.binary("fill", maximum, 2.**32)
    scale = cx.select(tiny, boost, 1.)
    cx.issue("mul", maximum, maximum, scale)
    power = cx.binary("mask_bits", maximum, 0x7f800000)
    safe = cx.select(valid, power, 1.)
    inverse = emit_recip(cx, safe, seed=lambda context, value: context.binary("recip_exact", value), steps=0)
    result = cx.temp(1, 4)
    for axis in range(4):
        component = cx.select(valid, quat.cols(axis), 0.)
        cx.issue("mul", component, component, scale)
        cx.issue("mul", result.cols(axis), component, inverse)
        cx.release(component)
    _math._release(cx, exponent, finite, pivot, maximum, positive, tiny, boost, scale, power, safe, inverse)
    return result, valid


def _rotation(cx, current, target, error):
    start, valid = _orientation(cx, current)
    goal, target_ok = _orientation(cx, target)
    cx.issue("mul", valid, valid, target_ok)
    inverse = _math.emit_quat_inv(cx, start)
    relative = _math.emit_quat_mul(cx, inverse, goal)
    _math._release(cx, start, goal, target_ok, inverse)
    scalar, vector = relative.cols(0), relative.cols(1, 3)
    magnitude = cx.binary("abs", scalar)
    half = cx.binary("le", magnitude, 0.)
    pivot = _pivot(cx, vector)
    key = cx.select(half, pivot, scalar)
    flip = cx.binary("lt", key, 0.)
    unit, length = emit_normalize3(cx, vector)
    angle = emit_atan2(cx, length, magnitude)
    cx.issue("scale", angle, angle, 2.)
    negative = cx.binary("neg", angle)
    cx.issue("copy_if", angle, negative, flip)
    for axis in range(3):
        cx.issue("mul", error.rows(axis, 1), unit.cols(axis), angle)
    _math._release(cx, relative, magnitude, half, pivot, key, flip, unit, length, angle, negative)
    return valid


def _solve(cx, inertia, rhs, diagonal=None):
    matrix = cx.binary("copy", inertia)
    if diagonal is not None:
        for axis in range(3):
            pivot = matrix.rows(axis, 1).cols(axis)
            cx.issue("add", pivot, pivot, diagonal.rows(axis, 1))
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    _math._release(cx, matrix, inverse, failed)


def emit(cx, model, constants):
    inertia, pos, vel, goal, speed, kp, kd, load, dt, low, high, enabled = (cx.fields[key] for key in BINDING.reads)
    error, raw, torque, qacc, valid = (cx.fields[key] for key in BINDING.writes)
    oriented = _rotation(cx, pos, goal, error)
    cx.issue("mul_rows", valid, enabled, oriented)
    cx.release(oriented)
    spring = cx.select(valid, kp, 0.)
    damping = cx.select(valid, kd, 0.)
    diagonal = cx.binary("mul_rows", spring, dt)
    cx.issue("add", diagonal, diagonal, damping)
    cx.issue("mul_rows", diagonal, diagonal, dt)
    cx.issue("mul_rows", raw, vel, dt)
    cx.issue("sub", raw, error, raw)
    cx.issue("mul", raw, spring, raw)
    cx.issue("sub", torque, speed, vel)
    cx.issue("mul", torque, damping, torque)
    cx.issue("add", raw, raw, torque)
    _math._release(cx, spring, damping)
    cx.issue("add", qacc, raw, load)
    _solve(cx, inertia, qacc, diagonal)
    cx.issue("mul", diagonal, diagonal, qacc)
    cx.issue("sub", raw, raw, diagonal)
    cx.release(diagonal)
    below = cx.binary("greater", low, raw)
    clipped = cx.select(below, low, raw)
    above = cx.binary("greater", clipped, high)
    cx.issue("copy_if", clipped, high, above)
    cx.issue("fill", torque, torque, 0.)
    cx.issue("copy_if", torque, clipped, valid)
    _math._release(cx, below, above, clipped)
    cx.issue("add", qacc, torque, load)
    _solve(cx, inertia, qacc)


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    sizes = {"inertia": (3, 3), "qpos": (1, 4), "target_qpos": (1, 4), "timestep": (1, 1)}
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(*sizes.get(name, (3, 1)))
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
               force_min, force_max, enabled):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        inputs = (inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
                  force_min, force_max, enabled)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)])


def bind(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True):
    inertia = np.asarray(inertia, np.float32)
    if inertia.ndim != 3 or inertia.shape[1:] != (3, 3) or not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError("Expected a symmetric batch of 3x3 inertia matrices")
    count = len(inertia)

    def vector(value, width=3, dtype=np.float32):
        return np.broadcast_to(np.asarray(value, dtype), (count, width))

    timestep = np.broadcast_to(np.asarray(timestep, np.float32).reshape(-1), (count,))
    fields = (inertia, vector(qpos, 4), vector(qvel), vector(target_qpos, 4), vector(target_qvel),
              vector(kp), vector(kd), vector(qfrc_applied), timestep, vector(force_min), vector(force_max),
              vector(enabled, dtype=bool))
    if (timestep <= 0).any() or (fields[5] < 0).any() or (fields[6] < 0).any() or (fields[9] > fields[10]).any():
        raise ValueError("Expected positive timestep, nonnegative gains and ordered force limits")
    outputs = [np.empty((count, 3), bool if name == "valid" else np.float32) for name in BINDING.writes]
    return _Data(count, np.float32, *fields, *outputs)


def step(*args, **kwargs):
    result = build().simulate(bind(*args, **kwargs))
    return tuple(getattr(result, name) for name in BINDING.writes)
