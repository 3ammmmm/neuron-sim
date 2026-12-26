"""Implicit synchronization of a runtime graph of scalar joints."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class


class SyncResult(NamedTuple):
    unlimited_force: np.ndarray
    edge_force: np.ndarray
    qfrc_actuator: np.ndarray
    qvel: np.ndarray


BINDING = Binding(
    "pd_sync_graph",
    ("inertia", "qpos", "qvel", "edges", "ratio", "target_phase", "target_velocity", "kp", "kd", "timestep",
     "force_min", "force_max", "enabled", "qfrc_applied", "torque_limit"),
    SyncResult._fields + ("failed",),
)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def execute_ops(slots, ops):
    for op, dst, left, right in ops:
        if op == "endpoint":
            nisa.tensor_scalar(dst=_conv._view(slots, dst), data=_conv._view(slots, left), op0=nl.equal,
                               operand0=right, engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, ((op, dst, left, right),))


def _project(cx, matrix, vector, dst, *, transpose=False):
    """Multiply J or J.T by a column, allowing strided input and output columns."""
    rows, width = matrix.shape
    strides = (1, width) if transpose else (width, 1)
    if transpose:
        rows, width = width, rows
    product = cx.temp(rows, width)
    block = _chol._pattern(cx, product, rows, width, width, 1)
    _chol._binary(cx, "broadcast_mul", block, _chol._pattern(cx, matrix, rows, width, *strides),
                  _chol._pattern(cx, vector, rows, width, 0, cx.shapes[vector.slot][-1]))
    cx.issue("sum_cols", dst, product)
    cx.release(product)


def _clip(cx, dst, value, low, high):
    mask = cx.binary("greater", low, value)
    cx.issue("copy", dst, value)
    cx.issue("copy_if", dst, low, mask)
    cx.issue("greater", mask, dst, high)
    cx.issue("copy_if", dst, high, mask)
    cx.release(mask)


def _solve(cx, matrix, torque):
    rhs = cx.binary("add", torque, cx.fields["qfrc_applied"])
    cx.issue("mul_rows", rhs, rhs, cx.fields["timestep"])
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    cx.issue("copy_if", cx.fields["failed"], failed, failed)
    cx.release(failed)
    cx.release(inverse)
    return rhs


def emit(cx, model=None, constants=()):
    fields = cx.fields
    mass, pos, vel, edges, ratio, phase, speed, kp, kd, dt, low, high, enabled, _, limit = (
        fields[name] for name in BINDING.reads)
    raw, force, torque, end = (fields[name] for name in SyncResult._fields)
    nv, nedge = pos.shape[0], ratio.shape[0]
    cx.issue("fill", fields["failed"], fields["failed"], 0.)
    moment = cx.temp(nedge, nv)
    source = cx.temp(nedge, 1)
    for joint in range(nv):
        column = moment.cols(joint)
        _chol._binary(cx, "endpoint", source.ref(), edges.cols(0).ref(), joint)
        _chol._binary(cx, "endpoint", column.ref(), edges.cols(1).ref(), joint)
        cx.issue("mul", source, ratio, source)
        cx.issue("sub", column, column, source)
    cx.release(source)

    rate = cx.temp(nedge, 1)
    _project(cx, moment, pos, raw)
    _project(cx, moment, vel, rate)
    cx.issue("sub", raw, phase, raw)
    cx.issue("mul_rows", force, rate, dt)
    cx.issue("sub", raw, raw, force)
    cx.issue("mul", raw, raw, kp)
    cx.issue("sub", rate, speed, rate)
    cx.issue("mul", rate, rate, kd)
    cx.issue("add", rate, rate, raw)
    cx.issue("fill", raw, raw, 0.)
    cx.issue("copy_if", raw, rate, enabled)
    cx.issue("mul_rows", rate, kp, dt)
    cx.issue("add", rate, rate, kd)
    damping = cx.select(enabled, rate, 0.)
    cx.issue("mul_rows", rate, damping, dt)

    effective = cx.temp(nv, nv)
    for joint in range(nv):
        cx.issue("mul", force, rate, moment.cols(joint))
        _project(cx, moment, force, effective.cols(joint), transpose=True)
    cx.release(rate)
    cx.issue("add", effective, mass, effective)
    _project(cx, moment, raw, torque, transpose=True)
    delta = _solve(cx, effective, torque)
    _project(cx, moment, delta, force)
    cx.release(delta)
    cx.issue("mul", force, damping, force)
    cx.release(damping)
    cx.issue("sub", raw, raw, force)
    clipped = cx.temp(nedge, 1)
    _clip(cx, clipped, raw, low, high)
    cx.issue("fill", force, force, 0.)
    cx.issue("copy_if", force, clipped, enabled)
    cx.release(clipped)
    load = cx.temp(nv, 1)
    _project(cx, moment, force, load, transpose=True)
    cx.release(moment)
    lower = cx.binary("neg", limit)
    _clip(cx, torque, load, lower, limit)
    cx.release(lower)
    cx.release(load)
    cx.issue("copy", effective, mass)
    delta = _solve(cx, effective, torque)
    cx.issue("add", end, vel, delta)
    cx.release(delta)
    cx.release(effective)


def build(m=None, G=1, *, nv=None, nedge=None):
    if m is not None:
        nv = m.nv if nv is None else nv
        nedge = m.nedge if nedge is None else nedge
        return m.cache((__name__, G, nv, nedge), lambda: build(G=G, nv=nv, nedge=nedge))
    if not isinstance(nv, int) or nv < 1 or not isinstance(nedge, int) or nedge < 1:
        raise ValueError("expected positive joint and edge capacities")
    cx = _conv.Context(G)
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        rows = nv if name in ("inertia", "qpos", "qvel", "qfrc_applied", "torque_limit", "qfrc_actuator") else nedge
        if name in ("timestep", "failed"):
            rows = 1
        width = nv if name == "inertia" else 2 if name == "edges" else 1
        dtype = nl.int32 if name in ("edges", "enabled") else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, qpos, qvel, edges, ratio, target_phase, target_velocity, kp, kd, timestep,
               force_min, force_max, enabled, qfrc_applied, torque_limit):
        inputs = (inertia, qpos, qvel, edges, ratio, target_phase, target_velocity, kp, kd, timestep,
                  force_min, force_max, enabled, qfrc_applied, torque_limit)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.int32 if index == outputs[-1] else nl.float32,
                             buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name in ("edges", "enabled") else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], types)


def bind(inertia, qpos, qvel, edges, ratio, target_phase, target_velocity, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True, qfrc_applied=0, torque_limit=np.inf):
    """Validate and broadcast raw fields only; one disabled slot represents an empty graph."""
    inertia = np.asarray(inertia, np.float32)
    if inertia.ndim != 3 or not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError("expected symmetric batched inertia")
    nenv, nv = inertia.shape[:2]
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu":
        raise ValueError("expected integer endpoint pairs")
    if (edges < 0).any() or (edges >= nv).any() or (edges[:, 0] == edges[:, 1]).any():
        raise ValueError("expected distinct in-range endpoints")
    if not len(edges):
        edges = np.zeros((1, 2), np.int32)
        ratio, target_phase, target_velocity, kp, kd, force_min, force_max, enabled = 1, 0, 0, 0, 0, 0, 0, False
    shape = (nenv, len(edges))
    ratio, target_phase, target_velocity, kp, kd, force_min, force_max = (
        np.broadcast_to(np.asarray(value, np.float32), shape)
        for value in (ratio, target_phase, target_velocity, kp, kd, force_min, force_max))
    qpos, qvel, qfrc_applied, torque_limit = (
        np.broadcast_to(np.asarray(value, np.float32), (nenv, nv))
        for value in (qpos, qvel, qfrc_applied, torque_limit))
    timestep = np.broadcast_to(np.asarray(timestep, np.float32).reshape(-1, 1), (nenv, 1))
    if not np.isfinite(ratio).all() or (ratio == 0).any() or not (torque_limit >= 0).all():
        raise ValueError("invalid ratio or torque limit")
    if (timestep <= 0).any() or (kp < 0).any() or (kd < 0).any() or (force_min > force_max).any():
        raise ValueError("invalid timestep, gains or force bounds")
    return _Data(nenv, np.float32, inertia, qpos, qvel, np.broadcast_to(edges.astype(np.int32), (*shape, 2)),
                 ratio, target_phase, target_velocity, kp, kd, timestep, force_min, force_max,
                 np.broadcast_to(np.asarray(enabled, bool).astype(np.int32), shape), qfrc_applied, torque_limit,
                 np.empty_like(ratio), np.empty_like(ratio), np.empty_like(qvel), np.empty(nenv, np.int32))


def step(inertia, qpos, qvel, edges, ratio, target_phase, target_velocity, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True, qfrc_applied=0, torque_limit=np.inf):
    data = bind(inertia, qpos, qvel, edges, ratio, target_phase, target_velocity, kp, kd, timestep,
                force_min, force_max, enabled, qfrc_applied, torque_limit)
    result = build(nv=data.qvel.shape[1], nedge=data.edges.shape[1]).simulate(data)
    if result.failed.any():
        raise ValueError("expected positive definite inertia")
    return SyncResult(result.unlimited_force[:, :len(edges)], result.edge_force[:, :len(edges)],
                      result.qfrc_actuator, result.qvel)
