"""Frozen-frame hybrid drives with a shared task-space implicit solve."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "pd_hybrid_force",
    ("xpos", "jacp", "qvel", "mass_response", "frame", "target_xpos", "target_vel", "target_force",
     "position_mask", "force_mask", "kp", "kd", "timestep", "force_min", "force_max", "enabled"),
    ("task_force", "unlimited_force", "qfrc_actuator", "qacc", "qvel", "velocity", "valid"),
)
HybridResult = namedtuple("HybridResult", BINDING.writes)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
_MASKS = ("position_mask", "force_mask", "enabled")


def _project(cx, vector):
    local = _math.emit_mat_t_vec(cx, cx.fields["frame"], vector)
    result = cx.temp(3 * vector.shape[0], 1)
    for task in range(vector.shape[0]):
        for axis in range(3):
            cx.issue("copy", result.rows(3 * task + axis, 1), local.rows(task, 1).cols(axis))
    cx.release(local)
    return result


def _matvec(cx, columns, vector):
    return _combine(cx, columns, [vector.rows(index, 1) for index in range(len(columns))])


def _combine(cx, columns, weights):
    result = cx.binary("mul_rows", columns[0], weights[0])
    for index, column in enumerate(columns[1:], 1):
        term = cx.binary("mul_rows", column, weights[index])
        cx.issue("add", result, result, term)
        cx.release(term)
    return result


def _sum(cx, dest, terms):
    _chol._binary(cx, "rhs_sum", _chol._pattern(cx, dest, 1, 1, 1, 0),
                  _chol._pattern(cx, terms, 1, terms.shape[0], 0, 1), None)


def _transpose_product(cx, columns, vector):
    result = cx.temp(len(columns), 1)
    for index, column in enumerate(columns):
        terms = cx.binary("mul", column, vector)
        _sum(cx, result.rows(index, 1), terms)
        cx.release(terms)
    return result


def _feedback(cx, system, mobile, speed, error):
    """Solve (I + sqrt(D) W sqrt(D)) y = b / sqrt(D) on tracking axes."""
    fields = cx.fields
    spring, damping, dt = fields["kp"], fields["kd"], fields["timestep"]
    weight = cx.binary("mul_rows", spring, dt)
    cx.issue("add", weight, weight, damping)
    cx.issue("mul_rows", weight, weight, dt)
    zero = cx.binary("fill", weight, 0.)
    track = cx.binary("greater", weight, zero)
    cx.release(zero)
    cx.issue("mul", track, track, mobile)
    cx.issue("mul", track, track, fields["position_mask"])
    cx.issue("add", fields["valid"], fields["valid"], track)
    safe = cx.select(track, weight, 1.)
    inverse_scale = emit_rsqrt(cx, safe)
    cx.release(safe)
    scale = cx.select(track, weight, 0.)
    cx.release(weight)
    cx.issue("mul", scale, scale, inverse_scale)

    delta = cx.binary("mul_rows", speed, dt)
    cx.issue("sub", delta, error, delta)
    cx.issue("mul", delta, delta, spring)
    residual = cx.binary("sub", fields["target_vel"], speed)
    cx.issue("mul", residual, residual, damping)
    cx.issue("add", delta, delta, residual)
    cx.release(residual)
    rhs = cx.select(track, delta, 0.)
    cx.release(delta)
    cx.release(track)
    cx.issue("mul", rhs, rhs, inverse_scale)
    cx.release(inverse_scale)
    for axis in range(system.shape[0]):
        column = system.cols(axis)
        cx.issue("mul", column, column, scale)
        cx.issue("mul_rows", column, column, scale.rows(axis, 1))
        pivot = column.rows(axis, 1)
        cx.issue("offset", pivot, pivot, 1.)
    inverse, failed = _chol.emit_factor(cx, system)
    _chol.emit_solve(cx, system, inverse, rhs)
    cx.release(inverse)
    cx.release(failed)
    cx.issue("mul", rhs, rhs, scale)
    cx.release(scale)
    return rhs


def emit(cx, model=None, constants=()):
    """Emit into resident tiles; qvel is updated only after the combined clip."""
    fields = cx.fields
    qvel, dt = fields["qvel"], fields["timestep"]
    size = fields["task_force"].shape[0]
    nv = qvel.shape[0]
    mass = [fields["mass_response"].cols(index) for index in range(nv)]
    jac = [_project(cx, fields["jacp"].cols(3 * index, 3)) for index in range(nv)]
    delta = cx.binary("sub", fields["target_xpos"], fields["xpos"])
    error = _project(cx, delta)
    cx.release(delta)
    response = [_matvec(cx, jac, column) for column in mass]
    system = cx.temp(size, size)
    mobile = cx.temp(size, 1)
    zero = cx.temp(1, 1)
    cx.issue("fill", zero, zero, 0.)
    for axis in range(size):
        column = _combine(cx, response, [row.rows(axis, 1) for row in jac])
        cx.issue("copy", system.cols(axis), column)
        flag = mobile.rows(axis, 1)
        cx.issue("greater", flag, column.rows(axis, 1), zero)
        cx.issue("mul", flag, flag, fields["enabled"].rows(axis // 3, 1))
        cx.release(column)
    for column in response:
        cx.release(column)
    cx.issue("mul", fields["valid"], mobile, fields["force_mask"])
    command = fields["task_force"]
    cx.issue("mul", command, fields["valid"], fields["target_force"])
    load = _transpose_product(cx, jac, command)
    loaded = _matvec(cx, mass, load)
    cx.release(load)
    cx.issue("mul_rows", loaded, loaded, dt)
    cx.issue("add", loaded, qvel, loaded)
    speed = _matvec(cx, jac, loaded)
    cx.release(loaded)
    feedback = _feedback(cx, system, mobile, speed, error)
    cx.issue("add", command, command, feedback)
    for tile in (feedback, system, mobile, speed, error):
        cx.release(tile)

    raw = _transpose_product(cx, jac, command)
    cx.issue("copy", fields["unlimited_force"], raw)
    for limit, left, right in (("force_min", fields["force_min"], raw), ("force_max", raw, fields["force_max"])):
        outside = cx.binary("greater", left, right)
        cx.issue("copy_if", raw, fields[limit], outside)
        cx.release(outside)
    driven = cx.temp(nv, 1)
    for index, column in enumerate(jac):
        magnitude = cx.binary("abs", column)
        cx.issue("mul", magnitude, magnitude, fields["valid"])
        flag = driven.rows(index, 1)
        _sum(cx, flag, magnitude)
        cx.release(magnitude)
        cx.issue("greater", flag, flag, zero)
        moving = cx.binary("greater", mass[index].rows(index, 1), zero)
        cx.issue("mul", flag, flag, moving)
        cx.release(moving)
    cx.release(zero)
    cx.issue("mul", fields["qfrc_actuator"], raw, driven)
    cx.release(raw)
    cx.release(driven)
    acceleration = _matvec(cx, mass, fields["qfrc_actuator"])
    cx.issue("copy", fields["qacc"], acceleration)
    cx.issue("mul_rows", acceleration, acceleration, dt)
    cx.issue("add", qvel, qvel, acceleration)
    cx.release(acceleration)
    velocity = _matvec(cx, jac, qvel)
    cx.issue("copy", fields["velocity"], velocity)
    cx.release(velocity)
    for column in jac:
        cx.release(column)


def build(m=None, G=1, *, nv=None, ntask=1):
    if m is not None:
        size = m.nv if nv is None else nv
        return m.cache((__name__, G, size, ntask), lambda: build(G=G, nv=size, ntask=ntask))
    if type(nv) is not int or type(ntask) is not int or min(nv, ntask) < 1:
        raise ValueError("Expected positive integer nv and ntask")
    cx = _conv.Context(G)
    shapes = dict(frame=(ntask, 9), jacp=(ntask, 3 * nv), mass_response=(nv, nv), enabled=(ntask, 1),
                  xpos=(ntask, 3), target_xpos=(ntask, 3), timestep=(1, 1))
    for name in ("qvel", "force_min", "force_max", "unlimited_force", "qfrc_actuator", "qacc"):
        shapes[name] = (nv, 1)
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        cx.fields[name] = cx.temp(*shapes.get(name, (3 * ntask, 1)))
    emit(cx)
    slots_shape, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    dtypes = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    cx.instructions["DMA"] = len(dtypes) + len(outputs)

    @nki.jit
    def kernel(xpos, jacp, qvel, mass_response, frame, target_xpos, target_vel, target_force,
               position_mask, force_mask, kp, kd, timestep, force_min, force_max, enabled):
        inputs = (xpos, jacp, qvel, mass_response, frame, target_xpos, target_vel, target_force,
                  position_mask, force_mask, kp, kd, timestep, force_min, force_max, enabled)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in slots_shape]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            dtype = nl.int32 if index == outputs[-1] else nl.float32
            out = nl.ndarray(slots_shape[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, slots_shape[:len(dtypes)], dtypes)


def bind(xpos, jacp, qvel, mass_response, frame, target_xpos, target_vel, target_force,
         position_mask, force_mask, kp, kd, timestep, force_min=-np.inf, force_max=np.inf, enabled=True):
    """Validate and broadcast runtime ports, without preparing any dynamics."""
    mass = np.asarray(mass_response)
    if mass.dtype != np.float32 or mass.ndim != 3 or mass.shape[1] != mass.shape[2]:
        raise ValueError("Expected float32 mass_response (nenv, nv, nv)")
    nenv, nv = mass.shape[:2]
    jacp, qvel = np.asarray(jacp, np.float32), np.asarray(qvel, np.float32)
    if (not nv or jacp.ndim != 4 or not jacp.shape[1] or jacp.shape[0] != nenv or jacp.shape[2:] != (nv, 3)
            or qvel.shape != (nenv, nv) or not np.array_equal(mass, mass.swapaxes(1, 2))):
        raise ValueError("Expected symmetric mass and compatible jacp, qvel")
    shape = (*jacp.shape[:2], 3)

    def batch(value, dims=shape):
        return np.broadcast_to(np.asarray(value, np.float32), dims)

    def mask(value, dims=shape):
        array = np.broadcast_to(value, dims)
        if not ((array == 0) | (array == 1)).all():
            raise ValueError("Expected binary masks")
        return array.astype(bool, copy=False)

    position, force = mask(position_mask), mask(force_mask)
    if (position & force).any():
        raise ValueError("Conflicting position and force modes")
    lower, upper = batch(force_min, qvel.shape), batch(force_max, qvel.shape)
    if not ((lower <= upper) & (lower < np.inf) & (upper > -np.inf)).all():
        raise ValueError("Expected ordered generalized force limits")
    kp, kd, dt = batch(kp), batch(kd), batch(timestep, (nenv,))
    if (kp < 0).any() or (kd < 0).any() or (dt <= 0).any():
        raise ValueError("Expected nonnegative gains and positive timestep")
    inputs = (batch(xpos), jacp, qvel, mass, batch(frame, (*shape, 3)), batch(target_xpos), batch(target_vel),
              batch(target_force), position, force, kp, kd, dt)
    if not all(np.isfinite(value).all() for value in inputs):
        raise ValueError("Expected finite task data")
    return _Data(nenv, np.float32, *inputs, lower, upper, mask(enabled, shape[:2]), np.empty(shape, np.float32),
                 np.empty_like(qvel), np.empty_like(qvel), np.empty_like(qvel), np.empty(shape, np.float32),
                 np.empty(shape, bool))


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(nv=data.qvel.shape[1], ntask=data.jacp.shape[1]).simulate(data)
    return HybridResult(*(getattr(result, name) for name in BINDING.writes))
