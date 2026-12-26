"""Discrete braking and implicit transmission PD in one resident NKI graph."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "pd_target_shaping",
    ("inertia", "actuator_moment", "actuator_length", "actuator_velocity", "command",
     "previous_length", "previous_velocity", "kp", "kd", "timestep", "velocity_min", "velocity_max",
     "acceleration_min", "acceleration_max", "reset", "enabled", "force_min", "force_max", "qfrc_applied"),
    ("target_length", "target_velocity", "actuator_force", "qfrc_actuator", "delta_qvel",
     "history_length", "history_velocity", "failed"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


class StepResult(NamedTuple):
    target_length: np.ndarray
    target_velocity: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    delta_qvel: np.ndarray
    history: tuple[np.ndarray, np.ndarray]


def _release(cx, *tiles):
    for tile in tiles:
        cx.release(tile)


def _seed(cx, value):
    return cx.binary("recip_exact", value)


def _limit(cx, value, bound, *, lower):
    mask = cx.binary("greater", bound, value) if lower else cx.binary("greater", value, bound)
    cx.issue("copy_if", value, bound, mask)
    cx.release(mask)


def _steps(cx, speed, brake):
    zero = cx.binary("fill", brake, 0.)
    positive = cx.binary("greater", brake, zero)
    cx.release(zero)
    ratio = emit_recip_or(cx, brake, positive, 0., seed=_seed, steps=0)
    cx.release(positive)
    cx.issue("mul", ratio, speed, ratio)
    cx.issue("scale", ratio, ratio, 2.)
    cx.issue("offset", ratio, ratio, 0.25)
    root = emit_rsqrt(cx, ratio)
    cx.issue("mul", root, root, ratio)
    cx.release(ratio)
    cx.issue("offset", root, root, -0.5)
    integer = cx.temp(*root.shape, dtype=nl.int32)
    cx.issue("copy", integer, root)
    count = cx.binary("copy", integer)
    cx.release(integer)
    below = cx.binary("greater", root, count)
    cx.issue("add", count, count, below)
    large = cx.binary("ge", root, 2.**23)
    cx.issue("copy_if", count, root, large)
    one = cx.binary("fill", count, 1.)
    _limit(cx, count, one, lower=True)
    _release(cx, root, below, large, one)
    return count


def _shape(cx):
    fields = cx.fields
    length, _, command, position, velocity, _, _, dt, vmin, vmax, amin, amax, reset, enabled = (
        fields[name] for name in BINDING.reads[2:16])
    target, rate = fields["target_length"], fields["target_velocity"]
    down = cx.binary("mul_rows", amin, dt)
    up = cx.binary("mul_rows", amax, dt)
    start = cx.select(reset, length, position)
    initial = cx.binary("copy", velocity)
    zero = cx.binary("fill", velocity, 0.)
    cx.issue("copy_if", initial, zero, reset)
    goal = cx.select(enabled, command, start)
    cx.issue("copy_if", goal, start, reset)
    error = cx.binary("sub", goal, start)
    cx.release(zero)
    negative = cx.binary("signbit", error)
    brake = cx.binary("neg", down)
    cx.issue("copy_if", brake, up, negative)
    inverse = emit_recip(cx, dt, seed=_seed, steps=0)
    direct = cx.binary("mul_rows", error, inverse)
    speed = cx.binary("abs", direct)
    _release(cx, error, inverse)
    count = _steps(cx, speed, brake)
    fraction = emit_recip(cx, count, seed=_seed, steps=0)
    cx.issue("mul", speed, speed, fraction)
    cx.issue("offset", count, count, -1.)
    cx.issue("mul", brake, brake, count)
    cx.issue("scale", brake, brake, 0.5)
    cx.issue("add", speed, speed, brake)
    reverse = cx.binary("neg", speed)
    cx.issue("copy_if", speed, reverse, negative)
    _release(cx, count, fraction, brake, reverse, negative)
    cx.issue("add", down, down, initial)
    cx.issue("add", up, up, initial)
    cx.release(initial)
    for bound, lower in ((down, True), (vmin, True), (up, False), (vmax, False)):
        _limit(cx, speed, bound, lower=lower)
    _release(cx, down, up)
    advanced = cx.binary("mul_rows", speed, dt)
    cx.issue("add", advanced, start, advanced)
    diff = cx.binary("sub", speed, direct)
    cx.issue("abs", diff, diff)
    arrived = cx.binary("le", diff, 0.)
    cx.issue("copy_if", advanced, goal, arrived)
    for output, old, new in ((target, position, advanced), (rate, velocity, speed)):
        cx.issue("copy", output, old)
        cx.issue("copy_if", output, new, enabled)
    _release(cx, direct, diff, arrived, start, goal, advanced, speed)
    cx.issue("copy", fields["history_length"], target)
    cx.issue("copy", fields["history_velocity"], rate)


def _matvec(cx, dst, matrix, vector, *, transpose=False):
    """Reduce the contraction axis only, using strided views for J.T and matrix columns."""
    rows, width = matrix.shape
    size, inner = (width, rows) if transpose else (rows, width)
    strides = (1, width) if transpose else (width, 1)
    products = cx.temp(size, inner)
    _chol._binary(cx, "broadcast_mul", _chol._pattern(cx, products, size, inner, inner, 1),
                  _chol._pattern(cx, matrix, size, inner, *strides),
                  _chol._pattern(cx, vector, size, inner, 0, cx.shapes[vector.slot][-1]))
    cx.issue("sum_cols", dst, products)
    cx.release(products)


def _effective(cx, mass, moment, damping, dt):
    nu, nv = moment.shape
    scale = cx.binary("mul_rows", damping, dt)
    weighted = cx.temp(nu, nv)
    _chol._binary(cx, "broadcast_mul", _chol._pattern(cx, weighted, nu, nv, nv, 1),
                  _chol._pattern(cx, moment, nu, nv, nv, 1), _chol._pattern(cx, scale, nu, nv, 1, 0))
    cx.release(scale)
    system = cx.temp(nv, nv)
    for column in range(nv):
        _matvec(cx, system.cols(column), moment, weighted.cols(column), transpose=True)
    cx.release(weighted)
    cx.issue("add", system, system, mass)
    return system


def _solve(cx, matrix, rhs, load, external, dt, failed):
    cx.issue("add", rhs, load, external)
    cx.issue("mul_rows", rhs, rhs, dt)
    inverse, bad = _chol.emit_factor(cx, matrix)
    cx.issue("copy_if", failed, bad, bad)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    _release(cx, inverse, bad, matrix)


def emit(cx, model, constants):
    """Emit shaping, joint feedback, saturation and the actual inertia solve."""
    _shape(cx)
    mass, moment, length, velocity = (cx.fields[name] for name in BINDING.reads[:4])
    kp, kd, dt = (cx.fields[name] for name in BINDING.reads[7:10])
    enabled, lower, upper, external = (cx.fields[name] for name in BINDING.reads[15:])
    target, rate, force, load, delta, _, _, failed = (cx.fields[name] for name in BINDING.writes)
    cx.issue("fill", failed, failed, 0.)
    damping = cx.binary("mul_rows", kp, dt)
    cx.issue("add", damping, damping, kd)
    free = cx.binary("sub", target, length)
    drift = cx.binary("mul_rows", velocity, dt)
    cx.issue("sub", free, free, drift)
    cx.issue("mul", free, free, kp)
    cx.issue("sub", drift, rate, velocity)
    cx.issue("mul", drift, drift, kd)
    cx.issue("add", free, free, drift)
    active = cx.select(enabled, damping, 0.)
    demand = cx.select(enabled, free, 0.)
    _release(cx, damping, free, drift)
    system = _effective(cx, mass, moment, active, dt)
    _matvec(cx, load, moment, demand, transpose=True)
    _solve(cx, system, delta, load, external, dt, failed)
    _matvec(cx, force, moment, delta)
    cx.issue("mul", force, active, force)
    cx.issue("sub", demand, demand, force)
    _limit(cx, demand, lower, lower=True)
    _limit(cx, demand, upper, lower=False)
    cx.issue("fill", force, force, 0.)
    cx.issue("copy_if", force, demand, enabled)
    _release(cx, active, demand)
    _matvec(cx, load, moment, force, transpose=True)
    _solve(cx, cx.binary("copy", mass), delta, load, external, dt, failed)


def build(m=None, G=1, *, nv=None, nu=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv, nu=m.nu))
    if type(nv) is not int or type(nu) is not int or min(nv, nu) < 1:
        raise ValueError("expected positive nv and nu")
    cx = _conv.Context(G)
    sizes = {"inertia": (nv, nv), "actuator_moment": (nu, nv), "timestep": (1, 1), "failed": (1, 1),
             "qfrc_applied": (nv, 1), "delta_qvel": (nv, 1), "qfrc_actuator": (nv, 1)}
    for name in BINDING.reads + BINDING.writes:
        dtype = nl.int32 if name in ("enabled", "reset") else nl.float32
        cx.fields[name] = cx.temp(*sizes.get(name, (nu, 1)), dtype=dtype)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, actuator_moment, actuator_length, actuator_velocity, command, previous_length,
               previous_velocity, kp, kd, timestep, velocity_min, velocity_max, acceleration_min,
               acceleration_max, reset, enabled, force_min, force_max, qfrc_applied):
        args = (inertia, actuator_moment, actuator_length, actuator_velocity, command, previous_length,
                previous_velocity, kp, kd, timestep, velocity_min, velocity_max, acceleration_min,
                acceleration_max, reset, enabled, force_min, force_max, qfrc_applied)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    inputs = tuple(np.int32 if name in ("reset", "enabled") else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], inputs)


def bind(inertia, actuator_moment, actuator_length, actuator_velocity, command, previous_length,
         previous_velocity, kp, kd, timestep, velocity_min, velocity_max, acceleration_min,
         acceleration_max, *, reset=False, enabled=True, force_min=-np.inf, force_max=np.inf, qfrc_applied=0):
    """Broadcast runtime ports without computing references or response on the host."""
    mass = np.asarray(inertia)
    moment = np.asarray(actuator_moment, np.float32)
    if mass.dtype != np.float32 or mass.ndim != 3 or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError("expected symmetric float32 inertia")
    if moment.ndim != 3 or moment.shape[::2] != mass.shape[:2]:
        raise ValueError("incompatible actuator_moment")
    nenv, nu, nv = moment.shape

    def port(value, size=nu):
        return np.broadcast_to(np.asarray(value, np.float32), (nenv, size))

    dt = np.asarray(timestep, np.float32)
    dt = port(dt[:, None] if dt.ndim == 1 else dt, 1)
    masks = tuple(np.broadcast_to(value, (nenv, nu)) for value in (reset, enabled))
    if any(mask.dtype != np.bool_ for mask in masks):
        raise ValueError("expected boolean masks")
    bounds = tuple(map(port, (velocity_min, velocity_max, acceleration_min, acceleration_max)))
    if not np.isfinite(dt).all() or (dt <= 0).any() or not all(np.isfinite(bound).all() for bound in bounds):
        raise ValueError("expected positive timestep and finite limits")
    if any((bound > 0).any() if index % 2 == 0 else (bound < 0).any() for index, bound in enumerate(bounds)):
        raise ValueError("intervals must include zero")
    fields = tuple(map(port, (actuator_length, actuator_velocity, command, previous_length, previous_velocity, kp, kd)))
    restart, active = masks
    advancing = active & ~restart
    if (not np.isfinite(fields[0][restart & active]).all() or not np.isfinite(fields[2][advancing]).all()
            or not all(np.isfinite(value[~(restart & active)]).all() for value in fields[3:5])
            or (advancing & ((fields[4] < bounds[0]) | (fields[4] > bounds[1]))).any()):
        raise ValueError("expected finite references and in-range previous velocity")
    if (fields[-2] < 0).any() or (fields[-1] < 0).any() or (port(force_min) > port(force_max)).any():
        raise ValueError("expected nonnegative gains and ordered force limits")
    outputs = [np.empty((nenv, size), np.float32) for size in (nu, nu, nu, nv, nv, nu, nu, 1)]
    return _Data(nenv, np.float32, mass, moment, *fields, dt, *bounds, *masks,
                 port(force_min), port(force_max), port(qfrc_applied, nv), *outputs)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(nv=data.inertia.shape[1], nu=data.actuator_moment.shape[1]).simulate(data)
    if result.failed.any():
        raise ValueError("expected positive definite inertia")
    return StepResult(result.target_length, result.target_velocity, result.actuator_force, result.qfrc_actuator,
                      result.delta_qvel, (result.history_length, result.history_velocity))
