"""Two bounded tension drives coupled through a runtime dense joint inertia."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "actuator_antagonistic",
    ("inertia", "actuator_moment", "actuator_length", "actuator_velocity", "rest_length", "kp", "kd",
     "preload", "differential", "timestep", "force_max", "enabled", "qfrc_applied"),
    ("tension", "active", "qfrc_actuator", "delta_qvel"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


class DriveResult(NamedTuple):
    tension: np.ndarray
    active: np.ndarray
    qfrc_actuator: np.ndarray
    delta_qvel: np.ndarray


def _dot(cx, left, right):
    product = cx.binary("mul", left, right)
    total = cx.temp(1, 1)
    _chol._binary(cx, "rhs_sum", _chol._pattern(cx, total, 1, 1, 1, 1),
                  _chol._pattern(cx, product, 1, product.shape[0], 0, 1), None)
    cx.release(product)
    return total


def _outer(cx, left, right):
    size = left.shape[0]
    result = cx.temp(size, size)
    _chol._binary(cx, "broadcast_mul", _chol._pattern(cx, result, size, size, size, 1),
                  _chol._pattern(cx, left, size, size, 1, 0), _chol._pattern(cx, right, size, size, 0, 1))
    return result


def _solve(cx, matrix, rhs):
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    cx.release(inverse)
    cx.release(matrix)
    return failed


def _clip(cx, value, limit):
    positive = cx.select(cx.binary("ge", value, 0.), value, 0.)
    return cx.select(cx.binary("greater", positive, limit), limit, positive)


def _bounds(cx, offset, slope, limit, zero):
    """Evaluate the opposite branch in equilibrium at each candidate endpoint."""
    op = cx.binary
    fixed, tension = [], []
    for side, other in ((0, 1), (1, 0)):
        finite = op("lt", limit[side], float("inf"))
        endpoint = cx.select(finite, limit[side], 0.)
        at_zero = _clip(cx, offset[other], limit[other])
        at_cap = _clip(cx, op("sub", offset[other], op("mul", slope[other], endpoint)), limit[other])
        above_zero = op("greater", offset[side], op("mul", slope[side], at_zero))
        demand = op("sub", offset[side], op("mul", slope[side], at_cap))
        capped = cx.select(op("greater", endpoint, demand), zero, finite)
        fixed.append(cx.select(above_zero, capped, 1.))
        tension.append(cx.select(capped, endpoint, 0.))
    return fixed, tension


def emit(cx, model, constants):
    """Emit one resident step and return all private slots to the caller's pool."""
    resident = set(range(len(cx.shapes))) - cx.free
    _emit_step(cx)
    for slot in set(range(len(cx.shapes))) - resident - cx.free:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _emit_step(cx):
    fields, op = cx.fields, cx.binary
    mass, moment, length, speed, rest, kp, kd, preload, diff, dt, limit, enabled, load = (
        fields[name] for name in BINDING.reads)
    tension, active, torque, delta = (fields[name] for name in BINDING.writes)
    size = mass.shape[0]
    zero = op("fill", dt, 0.)
    arms, bias, damping, gains, limits = [], [], [], [], []
    rhs = cx.temp(size, 3)
    for side, sign in enumerate(("add", "sub")):
        mask = enabled.rows(side, 1)
        arm = cx.temp(size, 1)
        for joint in range(size):
            cx.issue("copy", arm.rows(joint, 1), moment.rows(side, 1).cols(joint))
        valid = cx.temp(size, 1)
        cx.issue("fill", valid, valid, 1.)
        cx.issue("mul_rows", valid, valid, mask)
        arms.append(cx.select(valid, arm, 0.))
        cx.release(valid)
        cx.release(arm)
        cx.issue("copy", rhs.cols(side), arms[side])
        position, velocity, target, spring, damper, maximum = (
            cx.select(mask, tile.rows(side, 1), 0.) for tile in (length, speed, rest, kp, kd, limit))
        limits.append(maximum)
        drag = op("add", damper, op("mul", dt, spring))
        damping.append(drag)
        gains.append(op("mul", dt, drag))
        elastic = op("mul", spring, op("sub", position, target))
        bias.append(op("add", op("add", op(sign, preload, diff), elastic), op("mul", drag, velocity)))
    cx.issue("mul_rows", rhs.cols(2), load, dt)
    bad_mass = _solve(cx, op("copy", mass), rhs)
    offsets, slopes = [], []
    for side, arm in enumerate(arms):
        diagonal = op("offset", op("mul", gains[side], _dot(cx, arm, rhs.cols(side))), 1.)
        inverse = emit_recip(cx, diagonal)
        demand = op("add", bias[side], op("mul", damping[side], _dot(cx, arm, rhs.cols(2))))
        offsets.append(op("mul", demand, inverse))
        slopes.append(op("mul", op("mul", gains[side], _dot(cx, arm, rhs.cols(1 - side))), inverse))
    cx.release(rhs)
    fixed, bound = _bounds(cx, offsets, slopes, limits, zero)

    updates, forces = [], []
    for side, arm in enumerate(arms):
        feedback = cx.select(fixed[side], zero, gains[side])
        weighted = op("mul_rows", arm, feedback)
        updates.append(_outer(cx, arm, weighted))
        cx.release(weighted)
        forces.append(op("mul_rows", arm, cx.select(fixed[side], bound[side], bias[side])))
    cx.issue("add", updates[0], updates[0], updates[1])
    cx.release(updates[1])
    cx.issue("add", updates[0], mass, updates[0])
    cx.issue("sub", delta, load, op("add", *forces))
    cx.issue("mul_rows", delta, delta, dt)
    bad_effective = _solve(cx, updates[0], delta)
    bad = op("add", bad_mass, bad_effective)
    invalid = cx.temp(1, 1)
    cx.issue("fill", invalid, invalid, float("nan"))
    for side, arm in enumerate(arms):
        free = op("add", bias[side], op("mul", damping[side], _dot(cx, arm, delta)))
        value = tension.rows(side, 1)
        cx.issue("copy", value, _clip(cx, free, limits[side]))
        cx.issue("copy_if", value, bound[side], fixed[side])
        cx.issue("copy_if", value, invalid, bad)
        cx.issue("mul_rows", forces[side], arm, value)
    cx.issue("greater", active, tension, op("scale", enabled, 0.))
    cx.issue("add", torque, *forces)
    cx.issue("neg", torque, torque)


def build(m=None, G=1, *, nv=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv))
    if type(nv) is not int or nv < 1:
        raise ValueError("expected a positive joint count")
    cx = _conv.Context(G)
    sizes = {"inertia": (nv, nv), "actuator_moment": (2, nv),
             "preload": (1, 1), "differential": (1, 1), "timestep": (1, 1),
             "qfrc_applied": (nv, 1), "qfrc_actuator": (nv, 1), "delta_qvel": (nv, 1)}
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(*sizes.get(name, (2, 1)))
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(cx.fields)

    @nki.jit
    def kernel(inertia, actuator_moment, actuator_length, actuator_velocity, rest_length, kp, kd,
               preload, differential, timestep, force_max, enabled, qfrc_applied):
        inputs = (inertia, actuator_moment, actuator_length, actuator_velocity, rest_length, kp, kd,
                  preload, differential, timestep, force_max, enabled, qfrc_applied)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, ops)
        results = []
        for index, slot in enumerate(outputs):
            dtype = nl.int32 if index == 1 else nl.float32
            out = nl.ndarray(shapes[slot], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            results.append(out)
        return tuple(results)

    types = tuple(np.int32 if name == "enabled" else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(types)], types)


def bind(inertia, actuator_moment, actuator_length, actuator_velocity, rest_length, kp, kd,
         preload, differential, timestep, force_max=np.inf, enabled=True, qfrc_applied=0):
    mass = np.asarray(inertia, np.float32)
    if mass.ndim != 3 or not np.array_equal(mass, mass.swapaxes(1, 2)) or not np.isfinite(mass).all():
        raise ValueError("expected a finite symmetric inertia batch")
    count, size = mass.shape[:2]
    moment = np.asarray(actuator_moment, np.float32)
    if moment.shape != (count, 2, size):
        raise ValueError("expected actuator_moment of shape (nenv, 2, nv)")

    def column(value):
        array = np.asarray(value, np.float32)
        return np.broadcast_to(array[:, None] if array.ndim == 1 else array, (count, 1))

    pair = (count, 2)
    joints = (count, size)
    branches = [np.broadcast_to(np.asarray(value, np.float32), pair)
                for value in (actuator_length, actuator_velocity, rest_length, kp, kd, force_max)]
    mask = np.broadcast_to(np.asarray(enabled, bool), pair)
    commands = list(map(column, (preload, differential, timestep)))
    applied = np.broadcast_to(np.asarray(qfrc_applied, np.float32), joints)
    if not (all(np.isfinite(value).all() for value in (*commands, applied)) and np.isfinite(moment[mask]).all()
            and all(np.isfinite(value[mask]).all() for value in branches[:-1])):
        raise ValueError("expected finite inputs on enabled branches")
    if (commands[-1] <= 0).any() or not all((value[mask] >= 0).all() for value in branches[3:]):
        raise ValueError("expected positive timestep and nonnegative gains and limits")
    return _Data(count, np.float32, mass, moment, *branches[:-1], *commands, branches[-1], mask, applied,
                 np.empty(pair, np.float32), np.empty(pair, bool), np.empty(joints, np.float32),
                 np.empty(joints, np.float32))


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(nv=data.inertia.shape[1]).simulate(data)
    if not np.isfinite(result.tension).all():
        raise ValueError("expected positive definite inertia and effective inertia")
    return DriveResult(*(getattr(result, name) for name in BINDING.writes))
