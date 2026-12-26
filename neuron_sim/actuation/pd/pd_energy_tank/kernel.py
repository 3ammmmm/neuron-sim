"""Implicit transmission feedback with persistent, independently resettable energy tanks."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.actuation.pd.implicit_pd import _vector_seed
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "pd_energy_tank",
    ("inertia", "actuator_moment", "actuator_length", "qvel", "target_length", "target_velocity", "kp", "kd",
     "timestep", "energy", "capacity", "recovery_ratio", "reset", "initial_energy", "enabled", "qfrc_applied"),
    ("unlimited_force", "predicted_work", "demand", "scale", "actuator_force", "qfrc_actuator", "qvel",
     "actual_work", "spent", "braking", "recovered", "overflow", "dissipated", "energy"),
)
TankResult = namedtuple("TankResult", BINDING.writes)
_FIELDS = tuple(dict.fromkeys(BINDING.reads + BINDING.writes))
_Data = make_data_class(_FIELDS)
_MASKS = ("reset", "enabled")


def _groups(group_slots, nu):
    slots = np.asarray(group_slots)
    if slots.ndim != 2 or not len(slots) or slots.dtype.kind not in "iu" or np.any(slots < -1) or np.any(slots >= nu):
        raise ValueError("expected group rows of drive indices or -1")
    members = slots[slots >= 0]
    if np.unique(members).size != members.size:
        raise ValueError("duplicate drive")
    return tuple(tuple(sorted(int(index) for index in row if index >= 0)) for row in slots)


def _matvec(cx, matrix, vector, transpose=False):
    rows, width = matrix.shape
    pitch = cx.shapes[matrix.slot][-1]
    if transpose:
        rows, width = width, rows
    strides = (1, pitch) if transpose else (pitch, 1)
    product = cx.temp(rows, width)
    _chol._binary(cx, "broadcast_mul", _chol._pattern(cx, product, rows, width, width, 1),
                  _chol._pattern(cx, matrix, rows, width, *strides),
                  _chol._pattern(cx, vector, rows, width, 0, cx.shapes[vector.slot][-1]))
    result = cx.temp(rows, 1)
    cx.issue("sum_cols", result, product)
    cx.release(product)
    return result


def _factor(cx, matrix):
    inverse, failed = _chol.emit_factor(cx, matrix)
    cx.release(failed)
    return inverse


def _sum_groups(cx, groups, values, dest):
    cx.issue("fill", dest, dest, 0.)
    for group, members in enumerate(groups):
        total = dest.rows(group, 1)
        for drive in members:
            cx.issue("add", total, total, values.rows(drive, 1))


def _positive(cx, values):
    mask = cx.binary("le", values, 0.)
    result = cx.binary("copy", values)
    zero = cx.binary("fill", values, 0.)
    cx.issue("copy_if", result, zero, mask)
    cx.release(mask)
    cx.release(zero)
    return result


def _minimum(cx, dest, left, right):
    mask = cx.binary("greater", left, right)
    cx.issue("copy", dest, left)
    cx.issue("copy_if", dest, right, mask)
    cx.release(mask)


def emit(cx, groups, constants=()):
    """Emit into resident fields; qvel and energy are committed only after their last read."""
    fields = cx.fields
    (mass, moment, length, velocity, goal, speed, kp, kd, dt, energy, capacity, ratio, reset, initial,
     enabled, applied) = (fields[name] for name in BINDING.reads)
    raw, prediction, demand, scale, force, load, _, work, spent, braking, recovered, overflow, dissipated, _ = (
        fields[name] for name in BINDING.writes
    )
    nu, nv = moment.shape
    available = cx.select(reset, initial, energy)
    active_kp = cx.select(enabled, kp, 0.)
    active_kd = cx.select(enabled, kd, 0.)
    for drive in set(range(nu)).difference(*groups):
        for gain in (active_kp, active_kd):
            row = gain.rows(drive, 1)
            cx.issue("fill", row, row, 0.)

    shaft = _matvec(cx, moment, velocity)
    error = cx.binary("sub", goal, length)
    cx.issue("mul_rows", raw, shaft, dt)
    cx.issue("sub", error, error, raw)
    cx.issue("mul", raw, active_kp, error)
    cx.issue("sub", error, speed, shaft)
    cx.issue("mul", error, active_kd, error)
    cx.issue("add", raw, raw, error)
    cx.release(error)
    cx.release(shaft)
    damping = cx.binary("mul_rows", active_kp, dt)
    cx.issue("add", damping, active_kd, damping)
    cx.release(active_kp)
    cx.release(active_kd)

    weighted = cx.temp(nu, nv)
    cx.issue("mul_rows", force, damping, dt)
    _chol._binary(cx, "broadcast_mul", _chol._pattern(cx, weighted, nu, nv, nv, 1),
                  _chol._pattern(cx, moment, nu, nv, nv, 1), _chol._pattern(cx, force, nu, nv, 1, 0))
    effective = cx.temp(nv, nv)
    for column in range(nv):
        response = _matvec(cx, moment, weighted.cols(column), transpose=True)
        cx.issue("add", effective.cols(column), mass.cols(column), response)
        cx.release(response)
    cx.release(weighted)

    def solve(drives, lower, inverse):
        generalized = _matvec(cx, moment, drives, transpose=True)
        impulse = cx.binary("add", generalized, applied)
        cx.issue("mul_rows", impulse, impulse, dt)
        return generalized, _chol.emit_solve(cx, lower, inverse, impulse)

    inverse = _factor(cx, effective)
    free_load, delta = solve(raw, effective, inverse)
    cx.release(free_load)
    cx.release(inverse)
    cx.release(effective)
    correction = _matvec(cx, moment, delta)
    cx.release(delta)
    cx.issue("mul", correction, damping, correction)
    cx.issue("sub", raw, raw, correction)
    cx.release(correction)
    cx.release(damping)

    lower = cx.binary("copy", mass)
    inverse = _factor(cx, lower)

    def evaluate(drives, dest):
        generalized, end = solve(drives, lower, inverse)
        cx.issue("copy", load, generalized)
        cx.release(generalized)
        cx.issue("add", end, velocity, end)
        rate = _matvec(cx, moment, end)
        cx.issue("mul_rows", dest, drives, dt)
        cx.issue("mul", dest, dest, rate)
        cx.release(rate)
        return end

    cx.release(evaluate(raw, prediction))
    positive = _positive(cx, prediction)
    _sum_groups(cx, groups, positive, demand)
    limited = cx.binary("greater", demand, available)
    safe = cx.select(limited, demand, 1.)
    fraction = emit_div(cx, available, safe, seed=_vector_seed, steps=0)
    cx.issue("fill", scale, scale, 1.)
    cx.issue("copy_if", scale, fraction, limited)
    for tile in (limited, safe, fraction):
        cx.release(tile)
    zero = cx.binary("fill", raw, 0.)
    injecting = cx.binary("greater", positive, zero)
    cx.release(positive)
    cx.issue("copy", force, raw)
    for group, members in enumerate(groups):
        for drive in members:
            scaled = cx.binary("mul", raw.rows(drive, 1), scale.rows(group, 1))
            cx.issue("copy_if", force.rows(drive, 1), scaled, injecting.rows(drive, 1))
            cx.release(scaled)
    cx.release(injecting)

    budget = sum(map(len, groups))
    for attempt in range(budget + 1):
        end = evaluate(force, work)
        positive = _positive(cx, work)
        _sum_groups(cx, groups, positive, spent)
        cx.release(positive)
        if attempt == budget:
            cx.issue("copy", velocity, end)
        cx.release(end)
        if attempt < budget:
            over = cx.binary("greater", spent, available)
            cut = cx.binary("greater", work, zero)
            for group, members in enumerate(groups):
                for drive in members:
                    row = cut.rows(drive, 1)
                    cx.issue("mul", row, row, over.rows(group, 1))
            cx.issue("copy_if", force, zero, cut)
            cx.release(cut)
            cx.release(over)
    for tile in (zero, lower, inverse):
        cx.release(tile)
    negative = cx.binary("neg", work)
    regen = _positive(cx, negative)
    cx.release(negative)
    _sum_groups(cx, groups, regen, braking)
    cx.release(regen)
    remaining = cx.binary("sub", available, spent)
    cx.release(available)
    charge = cx.binary("mul", ratio, braking)
    space = cx.binary("sub", capacity, remaining)
    _minimum(cx, recovered, charge, space)
    cx.issue("sub", overflow, charge, recovered)
    cx.issue("sub", dissipated, braking, recovered)
    cx.issue("add", remaining, remaining, recovered)
    _minimum(cx, energy, capacity, remaining)
    for tile in (remaining, charge, space):
        cx.release(tile)


def _shapes(nv, nu, count):
    shapes = dict.fromkeys(_FIELDS, (nu, 1))
    shapes.update(inertia=(nv, nv), actuator_moment=(nu, nv), timestep=(1, 1))
    for name in ("qvel", "qfrc_actuator", "qfrc_applied"):
        shapes[name] = (nv, 1)
    for name in ("energy", "capacity", "recovery_ratio", "reset", "initial_energy", "demand", "scale", "spent",
                 "braking", "recovered", "overflow", "dissipated"):
        shapes[name] = (count, 1)
    return shapes


def build(m=None, G=1, *, nv=None, nu=None, group_slots=None):
    if m is not None:
        slots = m.group_slots if group_slots is None else group_slots
        key = (__name__, G, _groups(slots, m.nu))
        return m.cache(key, lambda: build(G=G, nv=m.nv, nu=m.nu, group_slots=slots))
    if not nv or not nu or min(nv, nu) < 1:
        raise ValueError("expected positive nv and nu")
    groups = _groups(group_slots, nu)
    cx = _conv.Context(G)
    for name, shape in _shapes(nv, nu, len(groups)).items():
        cx.fields[name] = cx.temp(*shape, dtype=nl.int32 if name in _MASKS else nl.float32)
    emit(cx, groups)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, moment, length, velocity, goal, speed, kp, kd, dt, energy, capacity, ratio, reset, initial,
               enabled, applied):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (inertia, moment, length, velocity, goal, speed, kp, kd, dt, energy, capacity, ratio, reset, initial,
                  enabled, applied)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], types)


def bind(inertia, actuator_moment, actuator_length, qvel, target_length, target_velocity, kp, kd, timestep,
         group_slots, energy, capacity, recovery_ratio, *, reset=False, initial_energy=0, enabled=True, qfrc_applied=0):
    """Pack a frame for a build with the same dimensions and group slots. Inertia must be SPD."""
    inputs = locals()
    moment = np.asarray(actuator_moment)
    nenv, nu, nv = moment.shape
    if np.shape(inertia) != (nenv, nv, nv) or np.shape(qvel) != (nenv, nv):
        raise ValueError("expected batched inertia and velocity matching actuator_moment")
    shapes = _shapes(nv, nu, len(_groups(group_slots, nu)))
    fields = {}
    for name, (rows, width) in shapes.items():
        shape = (nenv, rows, width) if name in ("inertia", "actuator_moment") else (nenv, rows)
        if name not in inputs:
            fields[name] = np.empty(shape, np.float32)
            continue
        value = np.asarray(inputs[name])
        if name in _MASKS and value.dtype != np.bool_:
            raise ValueError("expected boolean masks")
        if name in ("reset", "timestep") and value.ndim == 1:
            value = value[:, None]
        fields[name] = np.broadcast_to(value.astype(bool if name in _MASKS else np.float32, copy=False), shape)
    data = _Data(nenv, np.float32, **fields)
    if not np.array_equal(data.inertia, data.inertia.swapaxes(1, 2)):
        raise ValueError("expected symmetric inertia")
    if np.any(data.timestep <= 0) or np.any(data.kp < 0) or np.any(data.kd < 0):
        raise ValueError("expected positive timestep and nonnegative gains")
    if not np.all(np.isfinite(data.capacity) & (data.recovery_ratio >= 0) & (data.recovery_ratio <= 1)):
        raise ValueError("invalid capacity or recovery ratio")
    for mask, balance in ((data.reset, data.initial_energy), (~data.reset, data.energy)):
        if not np.all(~mask | ((balance >= 0) & (balance <= data.capacity))):
            raise ValueError("balance outside tank capacity")
    return data


def step(inertia, actuator_moment, actuator_length, qvel, target_length, target_velocity, kp, kd, timestep,
         group_slots, energy, capacity, recovery_ratio, *, reset=False, initial_energy=0, enabled=True, qfrc_applied=0):
    """Simulate a float32 frame. Pass the returned qvel and energy into the next frame."""
    data = bind(inertia, actuator_moment, actuator_length, qvel, target_length, target_velocity, kp, kd, timestep,
                group_slots, energy, capacity, recovery_ratio, reset=reset, initial_energy=initial_energy,
                enabled=enabled, qfrc_applied=qfrc_applied)
    program = build(nv=data.qvel.shape[1], nu=data.kp.shape[1], group_slots=group_slots)
    result = program.simulate(data)
    return TankResult(*(getattr(result, name) for name in BINDING.writes))
