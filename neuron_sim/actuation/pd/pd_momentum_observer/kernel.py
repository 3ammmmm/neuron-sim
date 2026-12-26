"""Standalone coupled implicit PD with per-drive momentum observer state."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "pd_momentum_observer",
    ("inertia", "qpos", "qvel", "target_qpos", "target_qvel", "kp", "kd", "timestep", "time_constant",
     "qfrc_applied", "qfrc_bias", "compensation_limit", "force_min", "force_max", "enabled", "observing",
     "reset", "old_prediction", "old_timestep", "old_estimate", "old_valid"),
    ("momentum", "residual", "compensation", "unlimited_force", "qfrc_actuator", "qacc",
     "prediction", "next_timestep", "estimate", "valid"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_MASKS = ("enabled", "observing", "reset", "old_valid", "valid")
_SCALARS = ("timestep", "old_timestep", "reset", "next_timestep")


class History(NamedTuple):
    prediction: np.ndarray
    timestep: np.ndarray
    estimate: np.ndarray
    valid: np.ndarray


class Result(NamedTuple):
    momentum: np.ndarray
    residual: np.ndarray
    compensation: np.ndarray
    unlimited_force: np.ndarray
    qfrc_actuator: np.ndarray
    qacc: np.ndarray
    history: History


def _clip(cx, value, lower, upper):
    result = cx.binary("copy", value)
    mask = cx.binary("greater", lower, value)
    cx.issue("copy_if", result, lower, mask)
    cx.issue("greater", mask, value, upper)
    cx.issue("copy_if", result, upper, mask)
    cx.release(mask)
    return result


def _observe(cx, momentum):
    fields = cx.fields
    valid = cx.temp(*momentum.shape, nl.int32)
    cx.issue("fill", valid, valid, 0)
    cx.issue("copy_if", valid, fields["observing"], fields["enabled"])
    ones = cx.binary("fill", momentum, 1.)
    keep = cx.select(valid, ones, 0.)
    owned = cx.select(fields["old_valid"], keep, 0.)
    active = cx.binary("lt", fields["reset"], 1)
    cx.issue("mul_rows", keep, owned, active)
    cx.release(active)
    cx.release(owned)
    delta = cx.binary("sub", momentum, fields["old_prediction"])
    residual = cx.select(keep, delta, 0.)
    cx.release(delta)
    previous = cx.select(keep, fields["old_estimate"], 0.)
    elapsed = cx.binary("mul_rows", ones, fields["timestep"])
    cx.issue("mul_rows", ones, ones, fields["old_timestep"])
    cx.issue("copy_if", elapsed, ones, keep)
    cx.release(ones)
    cx.release(keep)
    tau = fields["time_constant"]
    cx.issue("add", elapsed, elapsed, tau)
    cx.issue("mul", previous, previous, tau)
    cx.issue("add", previous, previous, residual)
    estimate = emit_div(cx, previous, elapsed)
    cx.release(previous)
    cx.release(elapsed)
    limit = fields["compensation_limit"]
    lower = cx.binary("neg", limit)
    feedback = cx.binary("neg", estimate)
    compensation = _clip(cx, feedback, lower, limit)
    cx.release(feedback)
    cx.release(lower)
    return valid, residual, estimate, compensation


def _solve(cx, inertia, rhs, diagonal=None):
    matrix = cx.binary("copy", inertia)
    if diagonal is not None:
        for axis in range(matrix.shape[0]):
            entry = matrix.rows(axis, 1).cols(axis)
            cx.issue("add", entry, entry, diagonal.rows(axis, 1))
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    cx.release(failed)
    cx.release(inverse)
    cx.release(matrix)


def emit(cx, model=None, constants=()):
    """Read resident fields, return output tiles in binding order. Inertia must be SPD."""
    fields = cx.fields
    mass, velocity, dt = fields["inertia"], fields["qvel"], fields["timestep"]
    momentum = _matvec.emit_jv(cx, mass, velocity)
    valid, residual, estimate, compensation = _observe(cx, momentum)
    enabled, kp, kd = fields["enabled"], fields["kp"], fields["kd"]
    error = cx.binary("sub", fields["target_qpos"], fields["qpos"])
    work = cx.binary("mul_rows", velocity, dt)
    cx.issue("sub", error, error, work)
    cx.issue("mul", error, error, kp)
    cx.issue("sub", work, fields["target_qvel"], velocity)
    cx.issue("mul", work, work, kd)
    cx.issue("add", error, error, work)
    request = cx.select(enabled, error, 0.)
    cx.release(error)
    cx.issue("add", request, request, compensation)
    cx.issue("mul_rows", work, kp, dt)
    cx.issue("add", work, work, kd)
    cx.issue("mul_rows", work, work, dt)
    diagonal = cx.select(enabled, work, 0.)
    cx.release(work)
    load = cx.binary("sub", fields["qfrc_applied"], fields["qfrc_bias"])
    response = cx.binary("add", request, load)
    _solve(cx, mass, response, diagonal)
    cx.issue("mul", response, response, diagonal)
    cx.release(diagonal)
    cx.issue("sub", request, request, response)
    cx.release(response)
    bounded = _clip(cx, request, fields["force_min"], fields["force_max"])
    actuator = cx.select(enabled, bounded, 0.)
    cx.release(bounded)
    cx.issue("add", load, load, actuator)
    advance = cx.binary("mul_rows", load, dt)
    cx.issue("add", advance, advance, momentum)
    prediction = cx.select(valid, advance, 0.)
    cx.release(advance)
    _solve(cx, mass, load)
    return momentum, residual, compensation, request, actuator, load, prediction, cx.binary("copy", dt), estimate, valid


def build(m=None, G=1, *, nv=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv))
    if not isinstance(nv, int) or nv < 1:
        raise ValueError("Expected positive nv")
    cx = _conv.Context(G)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(1 if name in _SCALARS else nv, nv if name == "inertia" else 1,
                                  nl.int32 if name in _MASKS else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}")
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, timestep, time_constant, qfrc_applied,
               qfrc_bias, compensation_limit, force_min, force_max, enabled, observing, reset, old_prediction,
               old_timestep, old_estimate, old_valid):
        inputs = (inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, timestep, time_constant, qfrc_applied,
                  qfrc_bias, compensation_limit, force_min, force_max, enabled, observing, reset, old_prediction,
                  old_timestep, old_estimate, old_valid)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _matvec.execute_ops(slots, ops, _chol.execute_ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    count = len(BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:count], tuple(np.dtype(kind) for kind in types[:count]))


def bind(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, timestep, time_constant,
         history=None, *, qfrc_applied=0, qfrc_bias=0, compensation_limit=np.inf,
         force_min=-np.inf, force_max=np.inf, enabled=True, observing=True, reset=False):
    """Pack a float32 array call without evaluating any observer or drive equations."""
    inertia = np.asarray(inertia)
    if (inertia.dtype != np.float32 or inertia.ndim != 3 or inertia.shape[1] < 1
            or not np.array_equal(inertia, inertia.swapaxes(1, 2))):
        raise ValueError("Expected a symmetric float32 inertia batch")
    shape = inertia.shape[:2]
    scalar = (shape[0], 1)

    def pack(name, value):
        array = np.asarray(value, bool if name in _MASKS else np.float32)
        if name in _SCALARS:
            return np.broadcast_to(array[:, None] if array.ndim == 1 else array, scalar)
        return np.broadcast_to(array, shape)

    values = (qpos, qvel, target_qpos, target_qvel, kp, kd, timestep, time_constant, qfrc_applied, qfrc_bias,
              compensation_limit, force_min, force_max, enabled, observing, reset)
    fields = {name: pack(name, value) for name, value in zip(BINDING.reads[1:-4], values, strict=True)}
    if (not np.isfinite(fields["timestep"]).all() or (fields["timestep"] <= 0).any()
            or (fields["kp"] < 0).any() or (fields["kd"] < 0).any()):
        raise ValueError("Expected positive timestep and nonnegative gains")
    if (not np.isfinite(fields["time_constant"]).all() or (fields["time_constant"] < 0).any()
            or not (fields["compensation_limit"] >= 0).all() or not (fields["force_min"] <= fields["force_max"]).all()):
        raise ValueError("Invalid time constant or limits")
    for index, name in enumerate(BINDING.reads[-4:]):
        size = scalar if name in _SCALARS else shape
        dtype = bool if name in _MASKS else np.float32
        field = np.zeros(size, dtype) if history is None else history[index]
        if field.shape != size or field.dtype != dtype:
            raise ValueError("History must match the drive batch and precision")
        fields[name] = field
    for name in BINDING.writes:
        fields[name] = np.empty(scalar if name in _SCALARS else shape, bool if name in _MASKS else np.float32)
    return _Data(shape[0], np.float32, inertia=inertia, **fields)


def unpack(data):
    history = History(data.prediction, data.next_timestep, data.estimate, data.valid)
    return Result(data.momentum, data.residual, data.compensation, data.unlimited_force,
                  data.qfrc_actuator, data.qacc, history)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    return unpack(build(nv=data.inertia.shape[1]).simulate(data))
