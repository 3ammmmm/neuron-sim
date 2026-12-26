"""World-frame implicit angular feedback with joint-space torque limits."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.actuation.pd.implicit_pd_ball.kernel import _pivot
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.actuation.pd.task_position_pd.kernel import _mark_nonfinite, _matmul, _view, execute_ops
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "implicit_orientation_pd",
    ("xquat", "jacr", "qvel", "mass_response", "target_xquat", "target_omega", "kp", "kd",
     "timestep", "force_min", "force_max", "enabled"),
    ("error", "response", "feedback", "unlimited_force", "qfrc_actuator", "qacc",
     "angular_acceleration", "valid", "bad_env"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)
OrientationResult = namedtuple("OrientationResult", BINDING.writes[:-1])


def _world_error(cx, current, target, error):
    inverse = _math.emit_quat_inv(cx, current)
    delta = _math.emit_quat_mul(cx, target, inverse)
    cx.release(inverse)
    scalar, vector = delta.cols(0), delta.cols(1, 3)
    magnitude = cx.binary("abs", scalar)
    half = cx.binary("le", magnitude, 0.)
    pivot = _pivot(cx, vector)
    key = cx.select(half, pivot, scalar)
    flip = cx.binary("lt", key, 0.)
    _math._release(cx, half, pivot, key)
    axis, length = emit_normalize3(cx, vector)
    angle = emit_atan2(cx, length, magnitude)
    cx.issue("scale", angle, angle, 2.)
    negative = cx.binary("neg", angle)
    cx.issue("copy_if", angle, negative, flip)
    for component in range(3):
        cx.issue("mul", error.rows(component, 1), axis.cols(component), angle)
    _math._release(cx, delta, magnitude, flip, axis, length, angle, negative)


def _feedback(cx, velocity, rhs, valid, bad):
    fields = cx.fields
    kp, kd, dt = fields["kp"], fields["kd"], fields["timestep"]
    cx.issue("mul_rows", rhs, velocity, dt)
    cx.issue("sub", rhs, fields["error"], rhs)
    cx.issue("mul", rhs, kp, rhs)
    cx.issue("sub", velocity, fields["target_omega"], velocity)
    cx.issue("mul", velocity, kd, velocity)
    cx.issue("add", rhs, rhs, velocity)

    weight = cx.binary("mul_rows", kp, dt)
    cx.issue("add", weight, kd, weight)
    cx.issue("mul_rows", weight, weight, dt)
    system = cx.binary("copy", fields["response"])
    diagonal = _view(cx, system, 3, 1, 4, 0)
    _chol._binary(cx, "strided_copy", _view(cx, velocity), diagonal, None)
    zero = cx.binary("fill", weight, 0.)
    cx.issue("greater", valid, velocity, zero)
    cx.issue("greater", velocity, weight, zero)
    cx.issue("mul", valid, valid, velocity)
    masked = cx.select(fields["enabled"], valid, 0.)
    cx.issue("copy", valid, masked)
    safe = cx.select(valid, weight, 1.)
    _math._release(cx, zero, masked, weight)
    inv_root = emit_rsqrt(cx, safe)
    cx.issue("mul", safe, safe, inv_root)
    cx.release(inv_root)
    scale = cx.select(valid, safe, 0.)
    inverse = emit_recip(cx, safe, seed=lambda context, value: context.binary("recip_exact", value), steps=0)
    cx.issue("mul", rhs, rhs, inverse)
    _math._release(cx, safe, inverse)
    reduced = cx.select(valid, rhs, 0.)
    for strides in ((1, 0), (0, 1)):
        _chol._binary(cx, "broadcast_mul", _view(cx, system), _view(cx, system),
                      _view(cx, scale, 3, 3, *strides))
    _chol._binary(cx, "strided_copy", _view(cx, velocity), diagonal, None)
    cx.issue("offset", velocity, velocity, 1.)
    _chol._binary(cx, "strided_copy", diagonal, _view(cx, velocity), None)
    pivots, failed = _chol.emit_factor(cx, system)
    _chol.emit_solve(cx, system, pivots, reduced)
    cx.issue("copy", bad, failed)
    cx.issue("mul", rhs, scale, reduced)
    _math._release(cx, system, pivots, failed, scale, reduced)


def emit(cx, model, constants):
    current, jacr, vel, mass, target = (cx.fields[name] for name in BINDING.reads[:5])
    error, response, feedback, raw, torque, qacc, angular, valid, bad = (cx.fields[name] for name in BINDING.writes)
    _world_error(cx, current, target, error)
    projected = cx.temp(3, vel.shape[0])
    _matmul(cx, projected, jacr, mass, transpose_left=True)
    _matmul(cx, response, projected, jacr)
    cx.release(projected)
    velocity = cx.temp(3, 1)
    _matmul(cx, velocity, jacr, vel, transpose_left=True)
    _feedback(cx, velocity, feedback, valid, bad)
    cx.release(velocity)
    _matmul(cx, raw, jacr, feedback)
    magnitude = cx.binary("mask_bits", jacr, 0x7fffffff)
    driven = cx.temp(*raw.shape)
    _matmul(cx, driven, magnitude, valid)
    cx.release(magnitude)
    zero = cx.binary("fill", raw, 0.)
    cx.issue("greater", driven, driven, zero)
    cx.release(zero)
    low, high = cx.fields["force_min"], cx.fields["force_max"]
    below = cx.binary("greater", low, raw)
    clipped = cx.select(below, low, raw)
    above = cx.binary("greater", clipped, high)
    cx.issue("copy_if", clipped, high, above)
    cx.issue("fill", torque, torque, 0.)
    cx.issue("copy_if", torque, clipped, driven)
    _math._release(cx, below, above, clipped, driven)
    _matmul(cx, qacc, mass, torque)
    _matmul(cx, angular, jacr, qacc, transpose_left=True)
    for field in (error, feedback, raw, torque, qacc, angular):
        _mark_nonfinite(cx, bad, field)
    for axis in range(3):
        _mark_nonfinite(cx, bad, response.cols(axis))


def build(m=None, G=1, *, nv=None):
    if m is not None:
        nv = m.nv if nv is None else nv
        return m.cache((__name__, G, nv), lambda: build(G=G, nv=nv))
    if type(nv) is not int or nv < 1:
        raise ValueError("nv must be a positive integer")
    cx = _conv.Context(G)
    dims = {name: (nv, 1) for name in ("qvel", "force_min", "force_max", "unlimited_force", "qfrc_actuator", "qacc")}
    dims.update(xquat=(1, 4), target_xquat=(1, 4), jacr=(nv, 3), mass_response=(nv, nv),
                response=(3, 3), timestep=(1, 1), bad_env=(1, 1))
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(*dims.get(name, (3, 1)), dtype=nl.int32 if name == "enabled" else nl.float32)
    emit(cx, m, ())
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}")
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(xquat, jacr, qvel, mass_response, target_xquat, target_omega, kp, kd, timestep,
               force_min, force_max, enabled):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (xquat, jacr, qvel, mass_response, target_xquat, target_omega, kp, kd, timestep,
                  force_min, force_max, enabled)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            dtype = nl.int32 if index in outputs[-2:] else nl.float32
            out = nl.ndarray(shapes[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 11 + (np.int32,))


def bind(xquat, jacr, qvel, mass_response, target_xquat, target_omega, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True):
    mass = np.asarray(mass_response)
    if mass.dtype != np.float32 or mass.ndim != 3 or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError("Expected symmetric float32 inverse mass batch")
    nenv, nv = mass.shape[:2]
    jac, vel = np.asarray(jacr, np.float32), np.asarray(qvel, np.float32)
    if jac.shape != (nenv, nv, 3) or vel.shape != (nenv, nv):
        raise ValueError("Incompatible jacr or qvel shape")

    def broadcast(value, *tail, dtype=np.float32):
        return np.broadcast_to(np.asarray(value, dtype), (nenv, *tail))

    active = broadcast(enabled, 3, dtype=bool)
    spring, damping = broadcast(kp, 3), broadcast(kd, 3)
    low, high, dt = broadcast(force_min, nv), broadcast(force_max, nv), broadcast(timestep)
    if (low > high).any() or (dt <= 0).any() or (active & ((spring < 0) | (damping < 0))).any():
        raise ValueError("Expected ordered limits, positive timestep and nonnegative active gains")
    return _Data(nenv, np.float32, broadcast(xquat, 4), jac, vel, mass, broadcast(target_xquat, 4),
                 broadcast(target_omega, 3), spring, damping, dt, low, high, active,
                 np.empty_like(spring), np.empty((nenv, 3, 3), np.float32), np.empty_like(spring),
                 np.empty_like(vel), np.empty_like(vel), np.empty_like(vel), np.empty_like(spring),
                 np.empty_like(active), np.empty(nenv, bool))


def step(xquat, jacr, qvel, mass_response, target_xquat, target_omega, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True):
    data = bind(xquat, jacr, qvel, mass_response, target_xquat, target_omega, kp, kd, timestep,
                force_min, force_max, enabled)
    result = build(nv=data.qvel.shape[1]).simulate(data)
    return OrientationResult(*(getattr(result, name) for name in OrientationResult._fields))
