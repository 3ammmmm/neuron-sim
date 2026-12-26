"""World-frame pose drive, with one coupled six-axis solve per environment."""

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
    "pose_implicit_pd",
    ("xpos", "xquat", "jac", "qvel", "mass_response", "target_xpos", "target_xquat", "target_vel",
     "kp", "kd", "timestep", "force_min", "force_max", "enabled"),
    ("error", "response", "feedback", "unlimited_force", "qfrc_actuator", "qacc", "delta_qvel",
     "qvel", "velocity", "xpos", "xquat", "valid"),
)
PoseResult = namedtuple("PoseResult", BINDING.writes)
_Data = make_data_class(tuple(dict.fromkeys(BINDING.reads + BINDING.writes)))


def _world_error(cx, current, target):
    inverse = _math.emit_quat_inv(cx, current)
    delta = _math.emit_quat_mul(cx, target, inverse)
    cx.release(inverse)
    vector = delta.cols(1, 3)
    pivot = cx.binary("copy", vector.cols(0))
    for index in (1, 2):
        candidate = vector.cols(index)
        magnitude, best = cx.binary("abs", candidate), cx.binary("abs", pivot)
        larger = cx.binary("greater", magnitude, best)
        cx.issue("copy_if", pivot, candidate, larger)
        _math._release(cx, magnitude, best, larger)
    scalar = delta.cols(0)
    cosine = cx.binary("abs", scalar)
    tie = cx.binary("le", cosine, 0.)
    key = cx.select(tie, pivot, scalar)
    flip = cx.binary("lt", key, 0.)
    _math._release(cx, pivot, tie, key)
    axis, length = emit_normalize3(cx, vector)
    angle = emit_atan2(cx, length, cosine)
    _math._release(cx, length, cosine, delta)
    cx.issue("scale", angle, angle, 2.)
    negative = cx.binary("neg", angle)
    cx.issue("copy_if", angle, negative, flip)
    result = _math._scale(cx, angle, axis)
    _math._release(cx, negative, flip, angle, axis)
    return result


def _matvec(cx, matrix, vector, *, transpose=False):
    """Reduce independent row products, allowing strided columns as vectors."""
    rows, width = matrix.shape
    pitch = cx.shapes[matrix.slot][-1]
    if transpose:
        rows, width = width, rows
    strides = (1, pitch) if transpose else (pitch, 1)
    terms = cx.temp(rows, width)
    result = cx.temp(rows, 1)
    product = _chol._pattern(cx, terms, rows, width, width, 1)
    _chol._binary(cx, "broadcast_mul", product, _chol._pattern(cx, matrix, rows, width, *strides),
                  _chol._pattern(cx, vector, rows, width, 0, cx.shapes[vector.slot][-1]))
    _chol._binary(cx, "rhs_sum", _chol._pattern(cx, result, rows, 1, 1, 0), product, None)
    cx.release(terms)
    return result


def _response(cx, jac, mass):
    response = cx.temp(6, 6)
    for axis in range(6):
        column = _matvec(cx, mass, jac.cols(axis))
        mobility = _matvec(cx, jac, column, transpose=True)
        cx.issue("copy", response.cols(axis), mobility)
        _math._release(cx, column, mobility)
    return response


def _solve(cx, response, error, speed, goal, kp, kd, dt, enabled):
    weight = cx.binary("mul_rows", kp, dt)
    cx.issue("add", weight, weight, kd)
    cx.issue("mul_rows", weight, weight, dt)
    diagonal = cx.temp(6, 1)
    for axis in range(6):
        cx.issue("copy", diagonal.rows(axis, 1), response.rows(axis, 1).cols(axis))
    zero = cx.binary("fill", weight, 0.)
    gained = cx.binary("greater", weight, zero)
    mobile = cx.binary("greater", diagonal, zero)
    cx.issue("mul", gained, gained, mobile)
    valid = cx.select(enabled, gained, 0.)
    _math._release(cx, mobile, diagonal, zero, gained)
    safe = cx.select(valid, weight, 1.)
    inverse_scale = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue("mul", inverse_scale, inverse_scale, valid)
    scale = cx.binary("mul", weight, inverse_scale)
    cx.release(weight)
    system = cx.temp(6, 6)
    block = _chol._pattern(cx, system, 6, 6, 6, 1)
    _chol._binary(cx, "broadcast_mul", block, _chol._pattern(cx, response, 6, 6, 6, 1),
                  _chol._pattern(cx, scale, 6, 6, 1, 0))
    _chol._binary(cx, "broadcast_mul", block, block, _chol._pattern(cx, scale, 6, 6, 0, 1))
    for axis in range(6):
        pivot = system.rows(axis, 1).cols(axis)
        cx.issue("offset", pivot, pivot, 1.)
    rhs = cx.binary("mul_rows", speed, dt)
    cx.issue("sub", rhs, error, rhs)
    cx.issue("mul", rhs, rhs, kp)
    damping = cx.binary("sub", goal, speed)
    cx.issue("mul", damping, damping, kd)
    cx.issue("add", rhs, rhs, damping)
    cx.issue("mul", rhs, rhs, inverse_scale)
    _math._release(cx, inverse_scale, damping)
    inverse, failed = _chol.emit_factor(cx, system)
    _chol.emit_solve(cx, system, inverse, rhs)
    _math._release(cx, system, inverse, failed)
    cx.issue("mul", rhs, scale, rhs)
    feedback = cx.select(valid, rhs, 0.)
    _math._release(cx, rhs, scale)
    return feedback, valid


def emit(cx, model, constants):
    position, quat, jac, start, mass, target, orientation, goal, kp, kd, dt, low, high, enabled = (
        cx.fields[name] for name in BINDING.reads)
    error = cx.temp(6, 1)
    rotation = _world_error(cx, quat, orientation)
    for axis in range(3):
        cx.issue("sub", error.rows(axis, 1), target.cols(axis), position.cols(axis))
        cx.issue("copy", error.rows(axis + 3, 1), rotation.cols(axis))
    cx.release(rotation)
    response = _response(cx, jac, mass)
    speed = _matvec(cx, jac, start, transpose=True)
    feedback, valid = _solve(cx, response, error, speed, goal, kp, kd, dt, enabled)
    cx.release(speed)
    raw = _matvec(cx, jac, feedback)
    magnitude = cx.binary("abs", jac)
    driven = _matvec(cx, magnitude, valid)
    cx.release(magnitude)
    below = cx.binary("greater", low, raw)
    clipped = cx.select(below, low, raw)
    above = cx.binary("greater", clipped, high)
    cx.issue("copy_if", clipped, high, above)
    submitted = cx.select(driven, clipped, 0.)
    _math._release(cx, below, above, driven, clipped)
    acceleration = _matvec(cx, mass, submitted)
    delta = cx.binary("mul_rows", acceleration, dt)
    end = cx.binary("add", start, delta)
    velocity = _matvec(cx, jac, end, transpose=True)
    linear, angular = (_math._join(cx, *(velocity.rows(offset + axis, 1) for axis in range(3)))
                       for offset in (0, 3))
    next_pos = _math.emit_scale_add(cx, position, dt, linear)
    axis, length = emit_normalize3(cx, angular)
    cx.issue("mul", length, dt, length)
    increment = _math.emit_axis_angle_to_quat(cx, axis, length)
    product = _math.emit_quat_mul(cx, increment, quat)
    next_quat = _math._normalize_quat(cx, product)
    _math._release(cx, linear, angular, axis, length, increment, product)
    mask = cx.temp(6, 1, nl.int32)
    cx.issue("copy", mask, valid)
    cx.release(valid)
    cx.fields.update(PoseResult(error, response, feedback, raw, submitted, acceleration, delta, end,
                                velocity, next_pos, next_quat, mask)._asdict())


def build(m=None, G=1, *, nv=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv))
    if type(nv) is not int or nv < 1:
        raise ValueError("expected positive nv")
    cx = _conv.Context(G)
    sizes = ((1, 3), (1, 4), (nv, 6), (nv, 1), (nv, nv), (1, 3), (1, 4), (6, 1), (6, 1),
             (6, 1), (1, 1), (nv, 1), (nv, 1), (6, 1))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name == "enabled" else nl.float32)
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    dtypes = tuple(cx.dtypes)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, jac, qvel, mass_response, target_xpos, target_xquat, target_vel, kp, kd,
               timestep, force_min, force_max, enabled):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (xpos, xquat, jac, qvel, mass_response, target_xpos, target_xquat, target_vel, kp, kd,
                  timestep, force_min, force_max, enabled)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(sizes)], (np.float32,) * (len(sizes) - 1) + (np.int32,))


def bind(xpos, xquat, jac, qvel, mass_response, target_xpos, target_xquat, target_vel, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True):
    mass = np.asarray(mass_response, np.float32)
    nenv, nv, width = mass.shape
    if nv != width or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError("expected symmetric inverse mass")
    if np.shape(jac) != (nenv, nv, 6) or np.shape(qvel) != (nenv, nv):
        raise ValueError("incompatible jac or qvel shape")
    values = (xpos, xquat, jac, qvel, mass, target_xpos, target_xquat, target_vel, kp, kd, timestep,
              force_min, force_max, np.asarray(enabled, bool))
    tails = ((3,), (4,), (nv, 6), (nv,), (nv, nv), (3,), (4,), (6,), (6,), (6,), (), (nv,), (nv,), (6,))
    fields = {name: np.broadcast_to(np.asarray(value, bool if name == "enabled" else np.float32), (nenv, *tail))
              for name, value, tail in zip(BINDING.reads, values, tails, strict=True)}
    if (fields["force_min"] > fields["force_max"]).any() or (fields["timestep"] <= 0).any():
        raise ValueError("expected ordered force bounds and positive timestep")
    if (fields["enabled"] & ((fields["kp"] < 0) | (fields["kd"] < 0))).any():
        raise ValueError("expected nonnegative active gains")
    for name, tail in zip(BINDING.writes, ((6,), (6, 6), (6,), *((nv,),) * 5, (6,), (3,), (4,), (6,)), strict=True):
        if name not in fields:
            fields[name] = np.empty((nenv, *tail), bool if name == "valid" else np.float32)
    return _Data(nenv, np.float32, **fields)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(nv=data.qvel.shape[1]).simulate(data)
    return PoseResult(*(getattr(result, name) for name in BINDING.writes))
