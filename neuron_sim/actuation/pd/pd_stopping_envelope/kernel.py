"""Standalone directional stopping envelope and coupled implicit PD step."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "pd_stopping_envelope",
    ("inertia", "qpos", "qvel", "target_qpos", "target_qvel", "kp", "kd", "qfrc_applied", "timestep",
     "lower", "upper", "brake_lower", "brake_upper", "velocity_min", "velocity_max", "force_min", "force_max",
     "enabled", "no_response"),
    ("stopping_lower", "stopping_upper", "velocity_min", "velocity_max", "target_qpos", "target_qvel",
     "limited", "infeasible", "actuator_force", "qvel"),
)
_NAMES = tuple(dict.fromkeys(BINDING.reads + BINDING.writes))
_Data = make_data_class(_NAMES)
StepResult = namedtuple("StepResult", BINDING.writes)


def _vector_seed(cx, denominator):
    return cx.binary("recip_exact", denominator)


def _reserve(cx, travel, approach, brake, zero, infinity):
    positive = cx.binary("greater", approach, zero)
    speed = cx.select(positive, approach, 0.)
    twice = cx.binary("add", brake, brake)
    available = cx.binary("greater", brake, zero)
    inverse = emit_recip_or(cx, twice, available, 0., seed=_vector_seed, steps=0)
    cx.issue("mul", speed, speed, speed)
    cx.issue("mul", speed, speed, inverse)
    cx.release(inverse)
    missing = cx.select(positive, infinity, 0.)
    distance = cx.select(available, speed, missing)
    for tile in (positive, speed, missing, available):
        cx.release(tile)
    remaining = cx.binary("sub", travel, distance)
    usable = cx.binary("greater", remaining, zero)
    budget = cx.select(usable, remaining, 0.)
    cx.release(remaining)
    cx.issue("mul", budget, budget, twice)
    cx.release(twice)
    cx.release(usable)
    nonzero = cx.binary("greater", budget, zero)
    safe = cx.select(nonzero, budget, 1.)
    root = emit_rsqrt(cx, safe)
    cx.issue("mul", root, root, budget)
    cx.release(safe)
    cx.release(budget)
    cx.release(nonzero)
    return distance, root


def _clip(cx, value, low, high, changed=None):
    below = cx.binary("greater", low, value)
    above = cx.binary("greater", value, high)
    result = cx.select(below, low, value)
    cx.issue("copy_if", result, high, above)
    for mask in (below, above):
        if changed is not None:
            cx.issue("copy_if", changed, mask, mask)
        cx.release(mask)
    return result


def _targets(cx):
    fields = cx.fields
    pos, vel = fields["qpos"], fields["qvel"]
    zero = cx.binary("fill", vel, 0.)
    infinity = cx.binary("fill", vel, float("inf"))
    down = cx.binary("sub", pos, fields["lower"])
    reverse = cx.binary("neg", vel)
    fields["stopping_lower"], low = _reserve(cx, down, reverse, fields["brake_lower"], zero, infinity)
    cx.issue("neg", low, low)
    cx.release(down)
    cx.release(reverse)
    up = cx.binary("sub", fields["upper"], pos)
    fields["stopping_upper"], high = _reserve(cx, up, vel, fields["brake_upper"], zero, infinity)
    cx.release(zero)
    cx.release(infinity)
    cx.release(up)
    conflict = cx.binary("greater", fields["velocity_min"], high)
    opposite = cx.binary("greater", low, fields["velocity_max"])
    cx.issue("copy_if", conflict, opposite, opposite)
    fields["infeasible"] = conflict
    cx.release(opposite)
    for name in ("velocity_min", "velocity_max"):
        fields[name] = _clip(cx, fields[name], low, high)
    cx.release(low)
    cx.release(high)
    changed = cx.binary("fill", pos, 0.)
    fields["target_qpos"] = _clip(cx, fields["target_qpos"], fields["lower"], fields["upper"], changed)
    fields["target_qvel"] = _clip(cx, fields["target_qvel"], fields["velocity_min"], fields["velocity_max"], changed)
    fields["limited"] = changed


def _solve(cx, matrix, rhs):
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    for tile in (matrix, inverse, failed):
        cx.release(tile)


def emit(cx, model, constants):
    """Rebind the ten output names to fresh tiles, preserving input storage."""
    fields = cx.fields
    vel, dt, fixed = fields["qvel"], fields["timestep"], fields["no_response"]
    _targets(cx)
    free = cx.binary("le", fixed, 0.)
    active = cx.binary("mul", free, fields["enabled"])
    load = cx.binary("mul", free, fields["qfrc_applied"])
    kp = cx.binary("mul", active, fields["kp"])
    kd = cx.binary("mul", active, fields["kd"])
    feedback = cx.binary("sub", fields["target_qpos"], fields["qpos"])
    delta = cx.binary("mul_rows", vel, dt)
    cx.issue("sub", feedback, feedback, delta)
    cx.issue("mul", feedback, feedback, kp)
    cx.issue("sub", delta, fields["target_qvel"], vel)
    cx.issue("mul", delta, delta, kd)
    cx.issue("add", feedback, feedback, delta)
    cx.release(delta)
    diagonal = cx.binary("mul_rows", kp, dt)
    cx.issue("add", diagonal, diagonal, kd)
    cx.issue("mul_rows", diagonal, diagonal, dt)
    cx.release(kp)
    cx.release(kd)

    mass = cx.temp(*fields["inertia"].shape)
    for axis in range(vel.shape[0]):
        column = mass.cols(axis)
        cx.issue("mul", column, fields["inertia"].cols(axis), free)
        cx.issue("mul_rows", column, column, free.rows(axis, 1))
        pivot = column.rows(axis, 1)
        cx.issue("add", pivot, pivot, fixed.rows(axis, 1))
    cx.release(free)
    effective = cx.binary("copy", mass)
    for axis in range(vel.shape[0]):
        pivot = effective.rows(axis, 1).cols(axis)
        cx.issue("add", pivot, pivot, diagonal.rows(axis, 1))
    rhs = cx.binary("add", feedback, load)
    _solve(cx, effective, rhs)
    cx.issue("mul", rhs, rhs, diagonal)
    cx.issue("sub", feedback, feedback, rhs)
    cx.release(diagonal)
    bounded = _clip(cx, feedback, fields["force_min"], fields["force_max"])
    force = cx.select(active, bounded, 0.)
    fields["actuator_force"] = force
    for tile in (active, bounded, feedback):
        cx.release(tile)
    cx.issue("add", rhs, force, load)
    cx.release(load)
    _solve(cx, mass, rhs)
    cx.issue("mul_rows", rhs, rhs, dt)
    cx.issue("add", rhs, vel, rhs)
    cx.issue("copy_if", rhs, vel, fixed)
    fields["qvel"] = rhs


def build(m=None, G=1, *, nv=None):
    if m is not None:
        size = m.nv if nv is None else nv
        return m.cache((__name__, G, size), lambda: build(G=G, nv=size))
    if type(nv) is not int or nv < 1:
        raise ValueError("expected positive nv")
    cx = _conv.Context(G)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(1 if name == "timestep" else nv, nv if name == "inertia" else 1)
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    types = tuple(nl.int32 if name in ("limited", "infeasible") else nl.float32 for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
               lower, upper, brake_lower, brake_upper, velocity_min, velocity_max, force_min, force_max,
               enabled, no_response):
        inputs = (inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
                  lower, upper, brake_lower, brake_upper, velocity_min, velocity_max, force_min, force_max,
                  enabled, no_response)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index, slot in enumerate(outputs):
            out = nl.ndarray(shapes[slot], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    dtypes = (np.float32,) * (len(BINDING.reads) - 2) + (np.int32, np.int32)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)], dtypes)


def bind(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         lower, upper, brake_lower, brake_upper, *, velocity_min=-np.inf, velocity_max=np.inf,
         force_min=-np.inf, force_max=np.inf, enabled=True, no_response=False):
    """Pack runtime inputs; the responsive inertia block must be positive definite."""
    inputs = locals()
    mass = np.asarray(inertia, np.float32)
    if mass.ndim != 3 or mass.shape[1] != mass.shape[2]:
        raise ValueError("expected batched square inertia")
    shape = mass.shape[:2]
    dt = np.asarray(timestep, np.float32)
    if dt.ndim == 1:
        dt = dt[:, None]
    fields = {"inertia": mass, "timestep": np.broadcast_to(dt, (shape[0], 1))}
    for name in BINDING.reads:
        if name not in fields:
            mask = name in ("enabled", "no_response")
            value = np.asarray(inputs[name], None if mask else np.float32)
            if mask and value.dtype != np.bool_:
                raise ValueError("expected boolean masks")
            fields[name] = np.broadcast_to(value, shape)
    for name in ("timestep", "qpos", "qvel", "target_qpos", "target_qvel", "lower", "upper",
                 "brake_lower", "brake_upper"):
        if not np.isfinite(fields[name]).all():
            raise ValueError(f"expected finite {name}")
    if (dt <= 0).any() or any((fields[name] < 0).any() for name in ("kp", "kd", "brake_lower", "brake_upper")):
        raise ValueError("expected positive timestep and nonnegative gains and braking")
    for low, high in (("lower", "upper"), ("velocity_min", "velocity_max"), ("force_min", "force_max")):
        if not (fields[low] <= fields[high]).all():
            raise ValueError(f"expected {low} <= {high}")
    for name in BINDING.writes:
        if name not in fields:
            fields[name] = np.empty(shape, bool if name in ("limited", "infeasible") else np.float32)
    return _Data(shape[0], np.float32, **fields)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(nv=data.qvel.shape[1]).simulate(data)
    return StepResult(*(getattr(result, name) for name in BINDING.writes))
