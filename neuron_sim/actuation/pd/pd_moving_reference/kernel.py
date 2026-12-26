"""One fused prescribed-frame pose drive, with world-axis feedback."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "pd_moving_reference",
    ("start_xpos", "start_xquat", "jac", "ref_xpos", "ref_xquat", "ref_vel", "start_qvel",
     "mass_response", "local_xpos", "local_xquat", "local_vel", "kp", "kd", "timestep",
     "force_min", "force_max", "enabled"),
    ("target_xpos", "target_xquat", "target_vel", "error", "response", "feedback", "unlimited_force",
     "qfrc_actuator", "qacc", "delta_qvel", "qvel", "velocity", "xpos", "xquat", "valid"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)
MovingReferenceResult = namedtuple("MovingReferenceResult", BINDING.writes)


def _shapes(nv):
    return (3, 4, (nv, 6), 3, 4, 6, nv, (nv, nv), 3, 4, 6, 6, 6, 1, nv, nv, 6,
            3, 4, 6, 6, (6, 6), 6, nv, nv, nv, nv, nv, 6, 3, 4, 6)


def _transport(cx):
    fields = cx.fields
    reference, frame = fields["ref_xquat"], fields["ref_vel"]
    offset = _math.emit_rotate(cx, fields["local_xpos"], reference)
    cx.issue("add", fields["target_xpos"], fields["ref_xpos"], offset)
    carried = _math.emit_cross(cx, frame.cols(3, 3), offset)
    cx.release(offset)
    cx.issue("add", carried, frame.cols(0, 3), carried)
    for start, base in ((0, carried), (3, frame.cols(3, 3))):
        relative = _math.emit_rotate(cx, fields["local_vel"].cols(start, 3), reference)
        cx.issue("add", fields["target_vel"].cols(start, 3), base, relative)
        cx.release(relative)
    cx.release(carried)
    product = _math.emit_quat_mul(cx, reference, fields["local_xquat"])
    unit = _math._normalize_quat(cx, product)
    cx.issue("copy", fields["target_xquat"], unit)
    _math._release(cx, product, unit)


def _error(cx):
    fields = cx.fields
    error = fields["error"]
    cx.issue("sub", error.cols(0, 3), fields["target_xpos"], fields["start_xpos"])
    inverse = _math.emit_quat_inv(cx, fields["start_xquat"])
    delta = _math.emit_quat_mul(cx, fields["target_xquat"], inverse)
    cx.release(inverse)
    key = cx.binary("copy", delta.cols(1))
    magnitude = cx.binary("abs", delta)
    largest = cx.binary("copy", magnitude.cols(1))
    for col in (2, 3):
        take = cx.binary("greater", magnitude.cols(col), largest)
        cx.issue("copy_if", key, delta.cols(col), take)
        cx.issue("copy_if", largest, magnitude.cols(col), take)
        cx.release(take)
    cx.issue("copy_if", key, delta.cols(0), magnitude.cols(0))
    flip = cx.binary("lt", key, 0.)
    _math._release(cx, magnitude, largest, key)
    negative = cx.binary("neg", delta)
    for col in range(4):
        cx.issue("copy_if", delta.cols(col), negative.cols(col), flip)
    _math._release(cx, negative, flip)
    axis, sine = emit_normalize3(cx, delta.cols(1, 3))
    angle = emit_atan2(cx, sine, delta.cols(0))
    cx.issue("scale", angle, angle, 2.)
    rotation = _math._scale(cx, angle, axis)
    cx.issue("copy", error.cols(3, 3), rotation)
    _math._release(cx, axis, sine, angle, delta, rotation)


def _matvec(cx, dst, matrix, vector, transpose=False):
    """Stride over rows or columns, reducing only the contraction dimension."""
    height, width = matrix.shape
    rows, cols = (width, height) if transpose else (height, width)
    row_stride, col_stride = (1, width) if transpose else (width, 1)
    pitch = cx.shapes[vector.slot][-1] if vector.shape[1] == 1 else 1
    pattern = _chol._pattern
    product = cx.temp(rows, cols)
    work = pattern(cx, product, rows, cols, cols, 1)
    _chol._binary(cx, "broadcast_mul", work, pattern(cx, matrix, rows, cols, row_stride, col_stride),
                  pattern(cx, vector, rows, cols, 0, pitch))
    _chol._binary(cx, "rhs_sum", pattern(cx, dst, rows, 1, 1, 0), work, None)
    cx.release(product)


def _assemble(cx, jac, mass, response):
    row = cx.temp(1, jac.shape[0])
    for axis in range(6):
        _matvec(cx, row, mass, jac.cols(axis), transpose=True)
        _matvec(cx, response.rows(axis, 1), jac, row, transpose=True)
    cx.release(row)


def _feedback(cx):
    fields = cx.fields
    dt, jac, response = fields["timestep"], fields["jac"], fields["response"]
    speed = cx.temp(1, 6)
    _matvec(cx, speed, jac, fields["start_qvel"], transpose=True)
    bias = _math._scale(cx, dt, speed)
    cx.issue("sub", bias, fields["error"], bias)
    spring = cx.select(fields["enabled"], fields["kp"], 0.)
    damping = cx.select(fields["enabled"], fields["kd"], 0.)
    cx.issue("mul", bias, spring, bias)
    cx.issue("sub", speed, fields["target_vel"], speed)
    cx.issue("mul", speed, damping, speed)
    cx.issue("add", bias, bias, speed)
    cx.release(speed)
    drag = _math.emit_scale_add(cx, damping, dt, spring)
    _math._release(cx, spring, damping)
    weight = _math._scale(cx, dt, drag)
    cx.release(drag)
    diagonal = cx.temp(1, 6)
    for axis in range(6):
        cx.issue("copy", diagonal.cols(axis), response.rows(axis, 1).cols(axis))
    zero = cx.binary("fill", weight, 0.)
    valid = cx.binary("greater", diagonal, zero)
    positive = cx.binary("greater", weight, zero)
    cx.issue("mul", valid, valid, positive)
    cx.issue("copy", fields["valid"], valid)
    _math._release(cx, zero, diagonal, positive)
    safe = cx.select(valid, weight, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.issue("mul", inverse, inverse, valid)
    scale = cx.binary("mul", weight, inverse)
    cx.issue("mul", bias, bias, inverse)
    _math._release(cx, weight, inverse, safe)
    system = cx.binary("mul_rows", response, scale)
    square = _chol._pattern(cx, system, 6, 6, 6, 1)
    _chol._binary(cx, "broadcast_mul", square, square, _chol._pattern(cx, scale, 6, 6, 1, 0))
    rhs = cx.temp(6, 1)
    for axis in range(6):
        row = system.rows(axis, 1)
        cx.issue("offset", row.cols(axis), row.cols(axis), 1.)
        cx.issue("copy", rhs.rows(axis, 1), bias.cols(axis))
    cx.release(bias)
    pivots, failed = _chol.emit_factor(cx, system)
    _chol.emit_solve(cx, system, pivots, rhs)
    for axis in range(6):
        cx.issue("mul", fields["feedback"].cols(axis), rhs.rows(axis, 1), scale.cols(axis))
    _math._release(cx, system, pivots, failed, rhs, scale)
    return valid


def _submit(cx, valid):
    fields = cx.fields
    jac, raw, force = fields["jac"], fields["unlimited_force"], fields["qfrc_actuator"]
    _matvec(cx, raw, jac, fields["feedback"])
    magnitude = cx.binary("abs", jac)
    driven = cx.temp(*raw.shape)
    _matvec(cx, driven, magnitude, valid)
    _math._release(cx, magnitude, valid)
    lower, upper = fields["force_min"], fields["force_max"]
    low = cx.binary("greater", lower, raw)
    high = cx.binary("greater", raw, upper)
    clipped = cx.select(low, lower, raw)
    cx.issue("copy_if", clipped, upper, high)
    cx.issue("fill", force, force, 0.)
    cx.issue("copy_if", force, clipped, driven)
    _math._release(cx, low, high, clipped, driven)
    _matvec(cx, fields["qacc"], fields["mass_response"], force)
    dt = fields["timestep"]
    delta = fields["delta_qvel"]
    pattern = _chol._pattern(cx, delta, 1, jac.shape[0], 0, 1)
    _chol._binary(cx, "broadcast_mul", pattern, _chol._pattern(cx, fields["qacc"], 1, jac.shape[0], 0, 1),
                  _chol._pattern(cx, dt, 1, jac.shape[0], 0, 0))
    cx.issue("add", fields["qvel"], fields["start_qvel"], delta)
    velocity = fields["velocity"]
    _matvec(cx, velocity, jac, fields["qvel"], transpose=True)
    position = _math.emit_scale_add(cx, fields["start_xpos"], dt, velocity.cols(0, 3))
    cx.issue("copy", fields["xpos"], position)
    cx.release(position)
    axis, speed = emit_normalize3(cx, velocity.cols(3, 3))
    cx.issue("mul", speed, dt, speed)
    increment = _math.emit_axis_angle_to_quat(cx, axis, speed)
    product = _math.emit_quat_mul(cx, increment, fields["start_xquat"])
    unit = _math._normalize_quat(cx, product)
    cx.issue("copy", fields["xquat"], unit)
    _math._release(cx, axis, speed, increment, product, unit)


def emit(cx, model, constants):
    _transport(cx)
    _error(cx)
    _assemble(cx, cx.fields["jac"], cx.fields["mass_response"], cx.fields["response"])
    _submit(cx, _feedback(cx))


def build(m=None, G=1, *, nv=None):
    if m is not None:
        size = m.nv if nv is None else nv
        return m.cache((__name__, G, size), lambda: build(G=G, nv=size))
    if not isinstance(nv, int) or nv < 1:
        raise ValueError("expected a positive nv")
    cx = _conv.Context(G)
    for name, shape in zip(BINDING.reads + BINDING.writes, _shapes(nv), strict=True):
        rows, width = shape if isinstance(shape, tuple) else (1, shape)
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in ("enabled", "valid") else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, jac, ref_xpos, ref_xquat, ref_vel, qvel, mass_response,
               local_xpos, local_xquat, local_vel, kp, kd, timestep, force_min, force_max, enabled):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (xpos, xquat, jac, ref_xpos, ref_xquat, ref_vel, qvel, mass_response,
                  local_xpos, local_xquat, local_vel, kp, kd, timestep, force_min, force_max, enabled)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 16 + (np.int32,))


def bind(xpos, xquat, jac, ref_xpos, ref_xquat, ref_vel, qvel, mass_response,
         target_xpos, target_xquat, target_vel, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True):
    """Pack local samples and initial conditions only, without world targets."""
    mass = np.asarray(mass_response)
    if mass.ndim != 3 or mass.dtype != np.float32 or mass.shape[1] != mass.shape[2]:
        raise ValueError("expected a square float32 inverse mass batch")
    nenv, nv = mass.shape[:2]
    if not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError("expected symmetric inverse mass")
    if np.shape(jac) != (nenv, nv, 6) or np.shape(qvel) != (nenv, nv):
        raise ValueError("incompatible jac or qvel shape")
    inputs = (xpos, xquat, jac, ref_xpos, ref_xquat, ref_vel, qvel, mass, target_xpos, target_xquat,
              target_vel, kp, kd, timestep, force_min, force_max, enabled)
    fields = {}
    for name, shape in zip(BINDING.reads + BINDING.writes, _shapes(nv), strict=True):
        tail = shape if isinstance(shape, tuple) else (shape,)
        size = (nenv,) if name == "timestep" else (nenv, *tail)
        dtype = bool if name in ("enabled", "valid") else np.float32
        if name in BINDING.reads:
            fields[name] = np.broadcast_to(np.asarray(inputs[len(fields)], dtype), size)
        else:
            fields[name] = np.empty(size, dtype)
    if (fields["force_min"] > fields["force_max"]).any() or (fields["timestep"] <= 0).any():
        raise ValueError("expected ordered force limits and positive timestep")
    for name in ("kp", "kd"):
        if (fields["enabled"] & (fields[name] < 0)).any():
            raise ValueError("expected nonnegative active gains")
    return _Data(nenv, np.float32, **fields)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(nv=data.jac.shape[1]).simulate(data)
    return MovingReferenceResult(*(getattr(result, name) for name in BINDING.writes))
