"""Coupled end-state PD with one clipping pass and a fresh inertia solve."""

from math import inf

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "implicit_pd_coupled",
    ("inertia", "qpos", "qvel", "target_qpos", "target_qvel", "kp", "kd", "qfrc_applied", "timestep",
     "force_min", "force_max", "enabled"),
    ("unlimited_force", "actuator_force", "qacc", "limit_branch", "failed"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _solve(cx, matrix, rhs):
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    cx.release(inverse)
    cx.issue("copy_if", cx.fields["failed"], failed, failed)
    cx.release(failed)


def emit(cx, model, constants):
    """Emit both solves into one context; lower with _chol.execute_ops."""
    mass, pos, vel, goal, speed, kp, kd, load, dt, low, high, enabled = (cx.fields[name] for name in BINDING.reads)
    raw, force, acc, branch, failed = (cx.fields[name] for name in BINDING.writes)
    cx.issue("fill", failed, failed, 0.)
    stiffness = cx.select(enabled, kp, 0.)
    damping = cx.select(enabled, kd, 0.)
    cx.issue("sub", raw, goal, pos)
    cx.issue("mul_rows", force, vel, dt)
    cx.issue("sub", raw, raw, force)
    cx.issue("mul", raw, raw, stiffness)
    cx.issue("sub", force, speed, vel)
    cx.issue("mul", force, force, damping)
    cx.issue("add", raw, raw, force)
    drag = cx.binary("mul_rows", stiffness, dt)
    cx.release(stiffness)
    cx.issue("add", drag, damping, drag)
    cx.release(damping)
    cx.issue("mul_rows", drag, drag, dt)
    matrix = cx.binary("copy", mass)
    for axis in range(mass.shape[0]):
        pivot = matrix.rows(axis, 1).cols(axis)
        cx.issue("add", pivot, pivot, drag.rows(axis, 1))
    cx.issue("add", acc, raw, load)
    _solve(cx, matrix, acc)
    cx.issue("mul", acc, drag, acc)
    cx.release(drag)
    cx.issue("sub", raw, raw, acc)

    below = cx.binary("greater", low, raw)
    above = cx.binary("greater", raw, high)
    cx.issue("sub", branch, above, below)
    cx.issue("mul", branch, branch, enabled)
    clipped = cx.select(below, low, raw)
    cx.issue("copy_if", clipped, high, above)
    cx.release(below)
    cx.release(above)
    cx.issue("fill", force, force, 0.)
    cx.issue("copy_if", force, clipped, enabled)
    cx.release(clipped)
    cx.issue("add", acc, force, load)
    cx.issue("copy", matrix, mass)
    _solve(cx, matrix, acc)
    cx.release(matrix)


def build(m=None, G=1, *, nv=None) -> _conv.Kernel:
    if m is not None:
        size = m.nv if nv is None else nv
        return m.cache((__name__, G, size), lambda: build(G=G, nv=size))
    if type(nv) is not int or nv < 1:
        raise ValueError("nv must be a positive build-time integer")
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        rows = 1 if name in ("timestep", "failed") else nv
        cx.fields[name] = cx.temp(rows, nv if name == "inertia" else 1)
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
        for position, index in enumerate(outputs):
            out = nl.ndarray(shapes[index], dtype=nl.float32 if position < 3 else nl.int32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = (np.float32,) * (len(BINDING.reads) - 1) + (np.int32,)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(dtypes)], dtypes)


def bind(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         force_min=-inf, force_max=inf, enabled=True):
    """Pack float32 runtime fields. limit_branch is -1/0/+1 for lower/free/upper."""
    mass = np.asarray(inertia, np.float32)
    if mass.ndim != 3 or mass.shape[1] != mass.shape[2] or (mass != mass.swapaxes(1, 2)).any():
        raise ValueError("Expected a symmetric inertia batch")
    shape = mass.shape[:2]
    dt = np.asarray(timestep, np.float32)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (shape[0], 1))
    fields = [np.broadcast_to(np.asarray(value, np.float32), shape) for value in
              (qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, force_min, force_max)]
    if (dt <= 0).any() or (fields[4] < 0).any() or (fields[5] < 0).any() or (fields[7] > fields[8]).any():
        raise ValueError("Expected positive timestep, nonnegative gains and ordered force limits")
    mask = np.broadcast_to(np.asarray(enabled, bool), shape)
    return _Data(shape[0], np.float32, mass, *fields[:7], dt, *fields[7:], mask,
                 *(np.empty(shape, np.float32) for _ in range(3)), np.empty(shape, np.int32), np.empty(shape[0], bool))


def step(*args, **kwargs):
    """Return unlimited force, submitted force and actual acceleration, as in the NumPy reference."""
    data = bind(*args, **kwargs)
    result = build(nv=data.inertia.shape[1]).simulate(data)
    if result.failed.any():
        raise ValueError("Expected positive definite inertia")
    return result.unlimited_force, result.actuator_force, result.qacc
