"""One frozen-Jacobian implicit step with runtime task-frame axis selection."""

from typing import NamedTuple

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


class SubspaceResult(NamedTuple):
    error: np.ndarray
    velocity_error: np.ndarray
    jac: np.ndarray
    response: np.ndarray
    feedback: np.ndarray
    task_force: np.ndarray
    qfrc_actuator: np.ndarray
    qacc: np.ndarray
    qvel: np.ndarray
    valid: np.ndarray


BINDING = Binding("pd_task_subspace", (
    "xpos", "xquat", "world_jac", "initial_qvel", "mass_response", "target_xpos", "target_xquat",
    "target_vel", "task_xquat", "active", "kp", "kd", "timestep", "force_min", "force_max",
), SubspaceResult._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _angular(cx, current, target):
    inverse = _math.emit_quat_inv(cx, current)
    delta = _math.emit_quat_mul(cx, target, inverse)
    cx.release(inverse)
    scalar, vector = delta.cols(0), delta.cols(1, 3)
    pivot = cx.binary("copy", vector.cols(0))
    magnitudes = cx.binary("abs", vector)
    for col in (1, 2):
        larger = cx.binary("greater", magnitudes.cols(col), magnitudes.cols(0))
        cx.issue("copy_if", pivot, vector.cols(col), larger)
        cx.issue("copy_if", magnitudes.cols(0), magnitudes.cols(col), larger)
        cx.release(larger)
    absolute = cx.binary("abs", scalar)
    zero = cx.binary("le", absolute, 0.)
    key = cx.select(zero, pivot, scalar)
    flip = cx.binary("lt", key, 0.)
    _math._release(cx, pivot, magnitudes, zero, key)
    axis, length = emit_normalize3(cx, vector)
    angle = emit_atan2(cx, length, absolute)
    negative = cx.binary("neg", angle)
    cx.issue("copy_if", angle, negative, flip)
    cx.issue("scale", angle, angle, 2.)
    result = _math._scale(cx, angle, axis)
    _math._release(cx, delta, absolute, axis, length, angle, negative, flip)
    return result


def _project(cx, fields):
    size = fields["jac"].shape[0]
    rows = cx.temp(size + 2, 6)
    angular = _angular(cx, fields["xquat"], fields["target_xquat"])
    cx.issue("sub", rows.rows(0, 1).cols(0, 3), fields["target_xpos"], fields["xpos"])
    cx.issue("copy", rows.rows(0, 1).cols(3, 3), angular)
    cx.release(angular)
    cx.issue("copy", rows.rows(1, 1), fields["target_vel"])
    cx.issue("copy", rows.rows(2, size), fields["world_jac"])
    rotation = _math.emit_quat_to_mat(cx, fields["task_xquat"])
    local = cx.temp(size + 2, 6)
    term = cx.temp(size + 2, 1)
    for axis in range(6):
        dest = local.cols(axis)
        for component in range(3):
            source = rows.cols(axis // 3 * 3 + component)
            cx.issue("mul_rows", term if component else dest, source, rotation.cols(3 * component + axis % 3))
            if component:
                cx.issue("add", dest, dest, term)
    _math._release(cx, rotation, term, rows)
    cx.issue("mul_rows", local, local, fields["active"])
    cx.issue("copy", fields["jac"], local.rows(2, size))
    for axis in range(6):
        for index, name in enumerate(("error", "velocity_error")):
            cx.issue("copy", fields[name].rows(axis, 1), local.rows(index, 1).cols(axis))
    cx.release(local)


def _multiply(cx, dest, left, right, *, transpose=False):
    """Reduce one output column at a time; AP strides transpose without moving data."""
    rows, cols = dest.shape
    inner = right.shape[0]
    scratch = cx.temp(rows, inner)
    product = _chol._pattern(cx, scratch, rows, inner, inner, 1)
    strides = (1, rows) if transpose else (inner, 1)
    matrix = _chol._pattern(cx, left, rows, inner, *strides)
    for col in range(cols):
        vector = _chol._pattern(cx, right.cols(col), rows, inner, 0, cols)
        _chol._binary(cx, "broadcast_mul", product, matrix, vector)
        cx.issue("sum_cols", dest.cols(col), scratch)
    cx.release(scratch)


def _solve(cx, fields, velocity):
    response, valid, rhs = (fields[name] for name in ("response", "valid", "feedback"))
    spring, damping, dt = (fields[name] for name in ("kp", "kd", "timestep"))
    weight = cx.binary("mul_rows", spring, dt)
    cx.issue("add", weight, weight, damping)
    cx.issue("mul_rows", weight, weight, dt)
    diagonal = cx.temp(6, 1)
    for axis in range(6):
        cx.issue("copy", diagonal.rows(axis, 1), response.rows(axis, 1).cols(axis))
    zero = cx.binary("fill", weight, 0.)
    cx.issue("greater", valid, diagonal, zero)
    driven = cx.binary("greater", weight, zero)
    cx.issue("mul", valid, valid, driven)
    _math._release(cx, diagonal, driven, zero)
    safe = cx.select(valid, weight, 1.)
    reciprocal = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue("mul", reciprocal, reciprocal, valid)
    scale = cx.binary("mul", weight, reciprocal)
    cx.release(weight)

    cx.issue("sub", fields["velocity_error"], fields["velocity_error"], velocity)
    cx.issue("mul_rows", rhs, velocity, dt)
    cx.issue("sub", rhs, fields["error"], rhs)
    cx.issue("mul", rhs, spring, rhs)
    drag = cx.binary("mul", damping, fields["velocity_error"])
    cx.issue("add", rhs, rhs, drag)
    cx.issue("mul", rhs, rhs, reciprocal)
    _math._release(cx, drag, reciprocal)

    system = cx.temp(6, 6)
    block = _chol._pattern(cx, system, 6, 6, 6, 1)
    _chol._binary(cx, "broadcast_mul", block, _chol._pattern(cx, response, 6, 6, 6, 1),
                  _chol._pattern(cx, scale, 6, 6, 1, 0))
    _chol._binary(cx, "broadcast_mul", block, block, _chol._pattern(cx, scale, 6, 6, 0, 1))
    for axis in range(6):
        entry = system.rows(axis, 1).cols(axis)
        cx.issue("offset", entry, entry, 1.)
    inverse, failed = _chol.emit_factor(cx, system)
    _chol.emit_solve(cx, system, inverse, rhs)
    cx.issue("mul", rhs, rhs, scale)
    _math._release(cx, system, inverse, failed, scale)
    lower, upper = fields["force_min"], fields["force_max"]
    below = cx.binary("greater", lower, rhs)
    above = cx.binary("greater", rhs, upper)
    clipped = cx.select(below, lower, rhs)
    cx.issue("copy_if", clipped, upper, above)
    force = fields["task_force"]
    cx.issue("fill", force, force, 0.)
    cx.issue("copy_if", force, clipped, valid)
    _math._release(cx, below, above, clipped)


def emit(cx, model, constants):
    fields = cx.fields
    _project(cx, fields)
    jac, mass = fields["jac"], fields["mass_response"]
    weighted = cx.temp(6, jac.shape[0])
    _multiply(cx, weighted, jac, mass, transpose=True)
    _multiply(cx, fields["response"], weighted, jac)
    cx.release(weighted)
    velocity = cx.temp(6, 1)
    _multiply(cx, velocity, jac, fields["initial_qvel"], transpose=True)
    _solve(cx, fields, velocity)
    cx.release(velocity)
    _multiply(cx, fields["qfrc_actuator"], jac, fields["task_force"])
    _multiply(cx, fields["qacc"], mass, fields["qfrc_actuator"])
    cx.issue("mul_rows", fields["qvel"], fields["qacc"], fields["timestep"])
    cx.issue("add", fields["qvel"], fields["initial_qvel"], fields["qvel"])


def _shapes(nv):
    joint, task = (nv, 1), (6, 1)
    inputs = ((1, 3), (1, 4), (nv, 6), joint, (nv, nv), (1, 3), (1, 4), (1, 6), (1, 4), (1, 6),
              task, task, (1, 1), task, task)
    outputs = (task, task, (nv, 6), (6, 6), task, task, joint, joint, joint, task)
    return inputs, outputs


def build(m=None, G=1, *, nv=None) -> _conv.Kernel:
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv))
    if not isinstance(nv, int) or nv < 1:
        raise ValueError("expected positive nv")
    cx = _conv.Context(G)
    inputs, outputs = _shapes(nv)
    for name, shape in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        cx.fields[name] = cx.temp(*shape)
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    indices = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, jac, qvel, mass, target_xpos, target_xquat, target_vel, task_xquat,
               active, kp, kd, timestep, force_min, force_max):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        args = (xpos, xquat, jac, qvel, mass, target_xpos, target_xquat, target_vel, task_xquat,
                active, kp, kd, timestep, force_min, force_max)
        for index, field in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index in indices:
            dtype = nl.int32 if index == indices[-1] else nl.float32
            out = nl.ndarray(shapes[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name == "active" else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], dtypes)


def bind(xpos, xquat, jac, qvel, mass_response, target_xpos, target_xquat, target_vel,
         task_xquat, active, kp, kd, timestep, force_min=-np.inf, force_max=np.inf):
    """Broadcast host inputs without computing any task-space quantities."""
    mass = np.asarray(mass_response)
    if mass.ndim != 3 or mass.dtype != np.float32 or mass.shape[1] != mass.shape[2]:
        raise ValueError("expected a float32 inverse mass batch")
    nenv, nv = mass.shape[:2]
    if np.shape(jac) != (nenv, nv, 6) or np.shape(qvel) != (nenv, nv):
        raise ValueError("incompatible jac or qvel shape")
    if not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError("expected symmetric mass response")
    values = (xpos, xquat, jac, qvel, mass, target_xpos, target_xquat, target_vel, task_xquat,
              active, kp, kd, timestep, force_min, force_max)
    inputs, outputs = _shapes(nv)
    fields = {}
    for name, shape, value in zip(BINDING.reads + BINDING.writes, inputs + outputs,
                                  values + (None,) * len(outputs), strict=True):
        tail = shape if name in ("world_jac", "mass_response", "jac", "response") else (shape[0] * shape[1],)
        host = (nenv,) if name == "timestep" else (nenv, *tail)
        dtype = bool if name in ("active", "valid") else np.float32
        fields[name] = (np.empty(host, dtype) if name in BINDING.writes else
                        np.broadcast_to(np.asarray(value, dtype), host))
    if ((fields["timestep"] <= 0).any() or (fields["kp"] < 0).any() or (fields["kd"] < 0).any()
            or (fields["force_min"] > fields["force_max"]).any()):
        raise ValueError("expected positive timestep, nonnegative gains and ordered force limits")
    return _Data(nenv, np.float32, **fields)


def step(xpos, xquat, jac, qvel, mass_response, target_xpos, target_xquat, target_vel,
         task_xquat, active, kp, kd, timestep, force_min=-np.inf, force_max=np.inf) -> SubspaceResult:
    data = bind(xpos, xquat, jac, qvel, mass_response, target_xpos, target_xquat, target_vel,
                task_xquat, active, kp, kd, timestep, force_min, force_max)
    result = build(nv=data.initial_qvel.shape[1]).simulate(data)
    return SubspaceResult(*(getattr(result, name) for name in BINDING.writes))
