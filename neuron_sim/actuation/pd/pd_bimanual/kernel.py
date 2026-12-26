"""Resident two-endpoint implicit feedback, with a shared joint space."""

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
    "pd_bimanual",
    ("xpos", "xquat", "origin_jac", "initial_qvel", "mass_response", "target_xpos", "target_xquat", "target_vel",
     "kp", "kd", "timestep", "force_min", "force_max", "enabled", "weight", "offset", "endpoint_enabled"),
    ("error", "jac", "velocity", "response", "unlimited_feedback", "feedback", "endpoint_force", "qfrc_actuator",
     "qacc", "qvel", "end_velocity", "valid"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)
BimanualResult = namedtuple("BimanualResult", BINDING.writes)


def _shapes(nv):
    pose, quat, wrench, mask = (2, 3), (2, 4), (2, 6), (2,)
    joint, jac = (nv,), (2, nv, 6)
    return (pose, quat, jac, joint, (nv, nv), pose, quat, wrench, wrench, wrench, (), wrench, wrench, mask, mask,
            pose, mask, wrench, jac, wrench, (12, 12), wrench, wrench, wrench, joint, joint, joint, wrench, wrench)


def _copy(cx, dst, src, strides=None):
    rows, width = dst.shape
    source = _chol._pattern(cx, src, rows, width, *(strides or (width, 1)))
    cx.ops.append(("repack", dst.ref(), source, None))
    cx.instructions["Vector"] += 1


def _execute(slots, ops):
    for op, dst, left, right in ops:
        if op == "repack":
            nisa.tensor_copy(dst=_conv._view(slots, dst), src=_chol._ap(slots, left), engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, ((op, dst, left, right),))


def _mul(cx, dst, left, right, left_stride, right_stride):
    def view(tile, strides):
        return _chol._pattern(cx, tile, *dst.shape, *strides)

    _chol._binary(cx, "broadcast_mul", view(dst, (cx.shapes[dst.slot][-1], 1)),
                  view(left, left_stride), view(right, right_stride))


def _product(cx, dst, left, right, transpose=False):
    """Accumulate outer products without mixing partitions or environments."""
    scratch = cx.temp(*dst.shape)
    for inner in range(left.shape[1]):
        row = right.cols(inner) if transpose else right.rows(inner, 1)
        _mul(cx, scratch if inner else dst, left.cols(inner), row, (left.shape[1], 0),
             (0, right.shape[1] if transpose else 1))
        if inner:
            cx.issue("add", dst, dst, scratch)
    cx.release(scratch)


def _rotation(cx, current, target):
    inverse = _math.emit_quat_inv(cx, current)
    delta = _math.emit_quat_mul(cx, target, inverse)
    cx.release(inverse)
    scalar, vector = delta.cols(0), delta.cols(1, 3)
    magnitude = cx.binary("abs", delta)
    pivot = cx.binary("copy", vector.cols(0))
    largest = magnitude.cols(1)
    for col in (2, 3):
        larger = cx.binary("greater", magnitude.cols(col), largest)
        cx.issue("copy_if", pivot, delta.cols(col), larger)
        cx.issue("copy_if", largest, magnitude.cols(col), larger)
        cx.release(larger)
    half_turn = cx.binary("le", magnitude.cols(0), 0.)
    key = cx.select(half_turn, pivot, scalar)
    negative = cx.binary("lt", key, 0.)
    axis, length = emit_normalize3(cx, vector)
    angle = emit_atan2(cx, length, magnitude.cols(0))
    cx.issue("scale", angle, angle, 2.)
    reverse = cx.binary("neg", angle)
    cx.issue("copy_if", angle, reverse, negative)
    result = _math._scale(cx, angle, axis)
    _math._release(cx, delta, magnitude, pivot, half_turn, key, negative, axis, length, angle, reverse)
    return result


def _geometry(cx, nv, mix, arm, rows, speed):
    fields = cx.fields
    sides = fields["endpoint_enabled"]
    both = cx.binary("mul", sides.rows(0, 1), sides.rows(1, 1))
    half = cx.binary("scale", both, .5)
    for side in range(2):
        cx.issue("sub", mix.rows(0, 1).cols(side), sides.rows(side, 1), half)
    cx.issue("neg", mix.rows(1, 1).cols(0), both)
    cx.issue("copy", mix.rows(1, 1).cols(1), both)
    desired_arm = _math.emit_rotate(cx, fields["offset"], fields["target_xquat"])
    cx.issue("sub", desired_arm, desired_arm, arm)
    linear = cx.binary("sub", fields["target_xpos"], fields["xpos"])
    cx.issue("add", linear, linear, desired_arm)
    angular = _rotation(cx, fields["xquat"], fields["target_xquat"])
    point = _math._join(cx, linear, angular)
    mixed = cx.temp(2, 6)
    for source, dest in ((point, fields["error"]), (fields["target_vel"], speed)):
        _product(cx, mixed, mix, source)
        _copy(cx, dest, mixed)
    _math._release(cx, both, half, desired_arm, linear, angular, point, mixed)

    shifted = cx.binary("copy", fields["origin_jac"])
    arms = cx.temp(2 * nv, 3)
    for side in range(2):
        _copy(cx, arms.rows(side * nv, nv), arm.rows(side, 1), (0, 1))
    delta = _math.emit_cross(cx, shifted.cols(3, 3), arms)
    cx.issue("add", shifted.cols(0, 3), shifted.cols(0, 3), delta)
    packed = cx.temp(2, nv * 6)
    transformed = cx.temp(2, nv * 6)
    _copy(cx, packed, shifted)
    _product(cx, transformed, mix, packed)
    _copy(cx, fields["jac"], transformed)
    for task in range(2):
        _copy(cx, rows.rows(6 * task, 6), transformed.rows(task, 1), (1, 6))
    _math._release(cx, shifted, arms, delta, packed, transformed)


def _solve(cx, speed):
    fields = cx.fields
    response, velocity, valid = (fields[name] for name in ("response", "velocity", "valid"))
    dt = fields["timestep"]
    weights = cx.binary("mul", fields["enabled"], fields["weight"])
    gains = cx.temp(2, 6)
    spring, damping = cx.temp(12, 1), cx.temp(12, 1)
    for name, dest in (("kp", spring), ("kd", damping)):
        _mul(cx, gains, fields[name], weights, (6, 1), (1, 0))
        _copy(cx, dest, gains)
    rhs = cx.binary("mul_rows", velocity, dt)
    cx.issue("sub", rhs, fields["error"], rhs)
    cx.issue("mul", rhs, spring, rhs)
    cx.issue("sub", speed, speed, velocity)
    cx.issue("mul", speed, damping, speed)
    cx.issue("add", rhs, rhs, speed)
    cx.issue("mul_rows", spring, spring, dt)
    cx.issue("add", damping, damping, spring)
    cx.issue("mul_rows", damping, damping, dt)
    diagonal = cx.temp(12, 1)
    _copy(cx, diagonal, response, (13, 0))
    zero = cx.binary("fill", diagonal, 0.)
    cx.issue("greater", valid, diagonal, zero)
    cx.issue("greater", diagonal, damping, zero)
    cx.issue("mul", valid, valid, diagonal)
    safe = cx.select(valid, damping, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.issue("mul", inverse, inverse, valid)
    cx.issue("mul", rhs, rhs, inverse)
    scale = cx.binary("mul", damping, inverse)
    _math._release(cx, weights, gains, spring, damping, diagonal, zero, safe, inverse)
    system = cx.temp(12, 12)
    _mul(cx, system, response, scale, (12, 1), (1, 0))
    _mul(cx, system, system, scale, (12, 1), (0, 1))
    for index in range(12):
        pivot = system.rows(index, 1).cols(index)
        cx.issue("offset", pivot, pivot, 1.)
    pivots, failed = _chol.emit_factor(cx, system)
    _chol.emit_solve(cx, system, pivots, rhs)
    raw, force = fields["unlimited_feedback"], fields["feedback"]
    cx.issue("mul", rhs, rhs, scale)
    cx.issue("fill", raw, raw, 0.)
    cx.issue("copy_if", raw, rhs, valid)
    lower, upper = fields["force_min"], fields["force_max"]
    below = cx.binary("greater", lower, raw)
    above = cx.binary("greater", raw, upper)
    cx.issue("copy_if", rhs, lower, below)
    cx.issue("copy_if", rhs, upper, above)
    cx.issue("fill", force, force, 0.)
    cx.issue("copy_if", force, rhs, valid)
    _math._release(cx, system, pivots, failed, rhs, scale, below, above)


def emit(cx, model, constants):
    fields = cx.fields
    nv = fields["initial_qvel"].shape[0]
    arm = _math.emit_rotate(cx, fields["offset"], fields["xquat"])
    mix, rows, speed = cx.temp(2, 2), cx.temp(12, nv), cx.temp(12, 1)
    _geometry(cx, nv, mix, arm, rows, speed)
    mobile = cx.temp(12, nv)
    _product(cx, mobile, rows, fields["mass_response"])
    _product(cx, fields["response"], mobile, rows, transpose=True)
    cx.release(mobile)
    _product(cx, fields["velocity"], rows, fields["initial_qvel"])
    _solve(cx, speed)
    loads = fields["endpoint_force"]
    pullback, force = cx.temp(2, 2), cx.temp(2, 6)
    _copy(cx, pullback, mix, (1, 2))
    _copy(cx, force, fields["feedback"])
    _product(cx, loads, pullback, force)
    moment = _math.emit_cross(cx, arm, loads.cols(0, 3))
    cx.issue("add", loads.cols(3, 3), loads.cols(3, 3), moment)
    transpose = cx.temp(nv, 12)
    _copy(cx, transpose, rows, (1, nv))
    _product(cx, fields["qfrc_actuator"], transpose, fields["feedback"])
    _product(cx, fields["qacc"], fields["mass_response"], fields["qfrc_actuator"])
    cx.issue("mul_rows", fields["qvel"], fields["qacc"], fields["timestep"])
    cx.issue("add", fields["qvel"], fields["initial_qvel"], fields["qvel"])
    _product(cx, fields["end_velocity"], rows, fields["qvel"])
    _math._release(cx, arm, mix, rows, speed, pullback, force, moment, transpose)


def build(m=None, G=1, *, nv=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv))
    if not nv or nv < 1:
        raise ValueError("expected positive nv")
    cx = _conv.Context(G)
    for name, shape in zip(BINDING.reads + BINDING.writes, _shapes(nv), strict=True):
        if name in ("jac", "origin_jac"):
            shape = (2 * nv, 6)
        elif shape == (2, 6) and name not in ("target_vel", "endpoint_force", "kp", "kd"):
            shape = (12, 1)
        elif len(shape) < 2:
            shape = (shape or (1,)) + (1,)
        cx.fields[name] = cx.temp(*shape)
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, jac, qvel, mass, goal, target, twist, kp, kd, dt, lower, upper, enabled, weight,
               offset, sides):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        inputs = (xpos, xquat, jac, qvel, mass, goal, target, twist, kp, kd, dt, lower, upper, enabled, weight,
                  offset, sides)
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        _execute(slots, ops)
        result = []
        for index in outputs:
            dtype = nl.int32 if index == outputs[-1] else nl.float32
            out = nl.ndarray(shapes[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name in ("enabled", "endpoint_enabled") else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:len(BINDING.reads)], dtypes)


def bind(xpos, xquat, jac, qvel, mass_response, target_xpos, target_xquat, target_vel, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True, weight=1, offset=0, endpoint_enabled=True):
    """Broadcast host inputs only; joint and task matrices remain device computations."""
    nenv, nv = np.shape(qvel)
    if np.shape(jac) != (nenv, 2, nv, 6) or np.shape(mass_response) != (nenv, nv, nv):
        raise ValueError("incompatible endpoint Jacobians or mass response")
    inputs = (xpos, xquat, jac, qvel, mass_response, target_xpos, target_xquat, target_vel, kp, kd, timestep,
              force_min, force_max, enabled, weight, offset, endpoint_enabled)
    shapes = _shapes(nv)
    arrays = [np.broadcast_to(np.asarray(value, np.float32), (nenv, *shape))
              for value, shape in zip(inputs, shapes[:len(inputs)], strict=True)]
    outputs = [np.empty((nenv, *shape), bool if name == "valid" else np.float32)
               for name, shape in zip(BINDING.writes, shapes[len(inputs):], strict=True)]
    return _Data(nenv, np.float32, *arrays, *outputs)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(nv=data.initial_qvel.shape[1]).simulate(data)
    return BimanualResult(*(getattr(result, name) for name in BINDING.writes))
