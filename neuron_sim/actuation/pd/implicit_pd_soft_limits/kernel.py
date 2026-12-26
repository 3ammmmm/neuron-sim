"""Fixed-round coupled drives and unilateral stops on resident environment tiles."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "implicit_pd_soft_limits",
    ("inertia", "qpos", "qvel", "target_qpos", "target_qvel", "kp", "kd", "qfrc_applied", "timestep",
     "lower", "upper", "limit_kp", "limit_kd", "force_min", "force_max", "enabled", "limited", "no_response"),
    ("actuator_force", "limit_force", "next_qvel", "active"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


class SoftLimitResult(NamedTuple):
    actuator_force: np.ndarray
    limit_force: np.ndarray
    qvel: np.ndarray
    active: np.ndarray


def _select_stops(cx, velocity, stops, drag, bias, gain, below):
    fields = cx.fields
    pos = fields["qpos"]
    end = cx.binary("mul_rows", velocity, fields["timestep"])
    cx.issue("add", end, pos, end)
    damping = cx.binary("mul", drag, velocity)
    cx.issue("fill", bias, bias, 0.)
    cx.issue("fill", gain, gain, 0.)
    above = cx.temp(*pos.shape)
    for low, bound, selected in ((False, fields["upper"], above), (True, fields["lower"], below)):
        left, right = (bound, pos) if low else (pos, bound)
        cx.issue("greater", selected, left, right)
        crosses = cx.binary("greater", bound, end) if low else cx.binary("greater", end, bound)
        cx.issue("add", selected, selected, crosses)
        cx.issue("mul", selected, selected, stops)
        displacement = cx.binary("sub", bound, pos)
        spring = cx.select(selected, displacement, 0.)
        cx.release(displacement)
        cx.issue("mul", spring, spring, fields["limit_kp"])
        left, right = (spring, damping) if low else (damping, spring)
        cx.issue("greater", crosses, left, right)
        cx.issue("mul", selected, selected, crosses)
        cx.issue("copy_if", bias, spring, selected)
        cx.issue("copy_if", gain, drag, selected)
        cx.release(spring)
        cx.release(crosses)
    for tile in (above, damping, end):
        cx.release(tile)


def emit(cx, model, constants, *, iterations=3):
    (inertia, pos, vel, goal, rate, kp, kd, applied, dt, lower, upper, stiffness, damping,
     minimum, maximum, enabled, limited, fixed) = (cx.fields[name] for name in BINDING.reads)
    actuator, reaction, velocity, active = (cx.fields[name] for name in BINDING.writes)
    size = pos.shape[0]
    responds = cx.binary("lt", fixed, 0.5)
    drive = cx.binary("mul", enabled, responds)
    stops = cx.binary("mul", limited, responds)
    load = cx.select(responds, applied, 0.)
    mass = cx.temp(size, size)
    for axis in range(size):
        column = mass.cols(axis)
        cx.issue("mul", column, inertia.cols(axis), responds)
        cx.issue("mul_rows", column, column, responds.rows(axis, 1))
        diagonal = column.rows(axis, 1)
        cx.issue("add", diagonal, diagonal, fixed.rows(axis, 1))
    factor = cx.binary("copy", mass)
    inverse, failed = _chol.emit_factor(cx, factor)
    cx.release(failed)
    error = cx.binary("sub", goal, pos)
    cx.issue("mul", error, error, kp)
    target = cx.binary("mul", rate, kd)
    cx.issue("add", error, error, target)
    pd_bias = cx.select(drive, error, 0.)
    cx.release(target)
    cx.release(error)
    drag = cx.binary("mul_rows", stiffness, dt)
    cx.issue("add", drag, drag, damping)
    gain = cx.binary("mul_rows", kp, dt)
    cx.issue("add", gain, gain, kd)
    pd_gain = cx.select(drive, gain, 0.)
    bias = cx.temp(size, 1)
    below = cx.temp(size, 1)
    zero = cx.binary("fill", pos, 0.)

    def implicit(offset, feedback):
        matrix = cx.binary("copy", mass)
        shift = cx.binary("mul_rows", feedback, dt)
        for axis in range(size):
            diag = matrix.rows(axis, 1).cols(axis)
            cx.issue("add", diag, diag, shift.rows(axis, 1))
        cx.issue("add", velocity, load, offset)
        cx.issue("mul", shift, feedback, vel)
        cx.issue("sub", velocity, velocity, shift)
        cx.release(shift)
        cx.issue("mul_rows", velocity, velocity, dt)
        pivots, bad = _chol.emit_factor(cx, matrix)
        cx.release(bad)
        _chol.emit_solve(cx, matrix, pivots, velocity)
        cx.release(pivots)
        cx.release(matrix)
        cx.issue("add", velocity, vel, velocity)

    mask = cx.temp(size, 1)
    for step in range(iterations + 1):
        if step:
            _select_stops(cx, velocity, stops, drag, bias, gain, below)
            combined = cx.binary("add", pd_bias, bias)
            feedback = cx.binary("add", pd_gain, gain)
            implicit(combined, feedback)
            cx.release(combined)
            cx.release(feedback)
        else:
            implicit(pd_bias, pd_gain)
        cx.issue("mul", actuator, pd_gain, velocity)
        cx.issue("sub", actuator, pd_bias, actuator)
        cx.issue("greater", mask, minimum, actuator)
        cx.issue("copy_if", actuator, minimum, mask)
        cx.issue("greater", mask, actuator, maximum)
        cx.issue("copy_if", actuator, maximum, mask)
        cx.issue("lt", mask, drive, 0.5)
        cx.issue("copy_if", actuator, zero, mask)
        if step:
            offset = cx.binary("add", actuator, bias)
            implicit(offset, gain)
            cx.release(offset)
            cx.issue("mul", reaction, gain, velocity)
            cx.issue("sub", reaction, bias, reaction)
            cx.issue("greater", mask, reaction, zero)
            negative = cx.binary("greater", zero, reaction)
            cx.issue("copy_if", mask, negative, below)
            cx.issue("copy_if", reaction, zero, mask)
            cx.release(negative)
        cx.issue("add", velocity, load, actuator)
        if step:
            cx.issue("add", velocity, velocity, reaction)
        cx.issue("mul_rows", velocity, velocity, dt)
        _chol.emit_solve(cx, factor, inverse, velocity)
        cx.issue("add", velocity, vel, velocity)
    cx.issue("copy_if", velocity, vel, fixed)
    cx.issue("greater", active, zero, reaction)
    cx.issue("greater", mask, reaction, zero)
    cx.issue("sub", active, active, mask)
    for tile in (responds, drive, stops, load, mass, factor, inverse, pd_bias, pd_gain, drag, gain, bias,
                 below, zero, mask):
        cx.release(tile)


def build(m=None, G=1, *, nv=None, iterations=3) -> _conv.Kernel:
    if m is not None:
        size = m.nv if nv is None else nv
        return m.cache((__name__, G, size, iterations), lambda: build(G=G, nv=size, iterations=iterations))
    for value in (nv, iterations):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError("expected positive integer nv and iterations")
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(1 if name == "timestep" else int(nv), int(nv) if name == "inertia" else 1)
    emit(cx, m, (), iterations=int(iterations))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
               lower, upper, limit_kp, limit_kd, force_min, force_max, enabled, limited, no_response):
        inputs = (inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
                  lower, upper, limit_kp, limit_kd, force_min, force_max, enabled, limited, no_response)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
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

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 15 + (np.int32,) * 3)


def bind(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         lower, upper, limit_kp, limit_kd, force_min=-np.inf, force_max=np.inf,
         enabled=True, limited=True, no_response=False):
    """Pack valid SPD inputs without doing any dynamics on the host."""
    mass = np.asarray(inertia)
    if mass.dtype != np.float32 or mass.ndim != 3 or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError("expected symmetric float32 inertia batch")
    shape = mass.shape[:2]
    masks = [np.broadcast_to(mask, shape) for mask in (enabled, limited, no_response)]
    if any(mask.dtype != np.bool_ for mask in masks):
        raise ValueError("expected boolean masks")
    dt = np.asarray(timestep, np.float32)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (shape[0], 1))
    fields = [np.broadcast_to(np.asarray(value, np.float32), shape) for value in
              (qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, lower, upper,
               limit_kp, limit_kd, force_min, force_max)]
    if not (dt > 0).all() or any(not (fields[index] >= 0).all() for index in (4, 5, 9, 10)):
        raise ValueError("expected positive timestep and nonnegative gains")
    if not ((fields[7] <= fields[8]) & (fields[11] <= fields[12])).all():
        raise ValueError("expected ordered bounds")
    return _Data(shape[0], np.float32, mass, *fields[:7], dt, *fields[7:], *masks,
                 *(np.empty(shape, np.float32) for _ in range(3)), np.empty(shape, np.int8))


def solve(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
          lower, upper, limit_kp, limit_kd, force_min=-np.inf, force_max=np.inf,
          enabled=True, limited=True, no_response=False, iterations=3):
    data = bind(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
                lower, upper, limit_kp, limit_kd, force_min, force_max, enabled, limited, no_response)
    result = build(nv=data.qvel.shape[1], iterations=iterations).simulate(data)
    return SoftLimitResult(*(getattr(result, name) for name in BINDING.writes))
