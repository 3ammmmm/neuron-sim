"""Fused moving-frame errors and duration-weighted history on resident tiles."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.actuation.pd.pd_rotation_slew.kernel import _arc
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

_HISTORY = ("duration", "squared_integral", "max_abs")
BINDING = Binding(
    "trajectory_error_view",
    ("xpos", "xquat", "velocity", "target_xpos", "target_xquat", "target_velocity", "dt", "valid", "reset",
     *_HISTORY),
    ("error", "rms", *_HISTORY),
)
_WIDTHS = (3, 4, 6, 3, 4, 6, 1, 1, 1, 1, 12, 12, 12, 12)
_Data = make_data_class(BINDING.reads + ("error", "rms"))
TrajectoryErrorState = namedtuple("TrajectoryErrorState", _HISTORY)
TrajectoryErrorView = namedtuple("TrajectoryErrorView", ("error", "rms", "state"))


def bind(xpos, xquat, velocity, target_xpos, target_xquat, target_velocity, dt, valid, *, state=None, reset_ids=()):
    """Validate and pack raw samples, reset membership and unmodified history."""
    nenv = len(xpos)
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError("reset_ids must be an integer sequence")
    if (ids < 0).any() or (ids >= nenv).any():
        raise IndexError("reset_ids outside batch")
    reset = np.zeros(nenv, bool)
    if ids.size:
        reset[ids] = True
    if state is None:
        state = TrajectoryErrorState(np.zeros(nenv, np.float32), np.zeros((nenv, 12), np.float32),
                                     np.zeros((nenv, 12), np.float32))
    fields = (xpos, xquat, velocity, target_xpos, target_xquat, target_velocity, dt, valid, reset, *state)
    for name, field, width in zip(BINDING.reads, fields, _WIDTHS[:len(fields)], strict=True):
        shape = (nenv,) if width == 1 else (nenv, width)
        dtype = np.bool_ if name in ("valid", "reset") else np.float32
        if field.shape != shape or field.dtype != dtype:
            raise ValueError(f"{name} must have shape {shape} and dtype {dtype}")
    if not np.isfinite(dt[valid]).all() or (dt[valid] < 0).any():
        raise ValueError("valid durations must be finite and nonnegative")
    return _Data(nenv, np.float32, *fields, np.empty((nenv, 12), np.float32), np.empty((nenv, 12), np.float32))


def trajectory_error_view(*args, **kwargs):
    result = build().simulate(bind(*args, **kwargs))
    return TrajectoryErrorView(result.error, result.rms,
                               TrajectoryErrorState(result.duration, result.squared_integral, result.max_abs))


def _masked(cx, mask, source):
    result = cx.binary("fill", source, 0.)
    for col in range(source.shape[1]):
        cx.issue("copy_if", result.cols(col), source.cols(col), mask)
    return result


def _errors(cx):
    fields = cx.fields
    pos, quat, velocity, target_pos, target_quat, target_vel = (
        _masked(cx, fields["valid"], fields[name]) for name in BINDING.reads[:6])
    target = _math._normalize_quat(cx, target_quat)
    inverse = _math.emit_quat_inv(cx, target)
    actual = _math._normalize_quat(cx, quat)
    relative = _math.emit_quat_mul(cx, inverse, actual)
    axis, angle = _arc(cx, relative)
    rotation = _math._scale(cx, angle, axis)
    _math._release(cx, target, actual, quat, target_quat, relative, axis, angle)
    offset = cx.binary("sub", pos, target_pos)
    delta = cx.binary("sub", velocity, target_vel)
    carried = _math.emit_cross(cx, target_vel.cols(3, 3), offset)
    linear = cx.binary("sub", delta.cols(0, 3), carried)
    _math._release(cx, pos, target_pos, velocity, target_vel, carried)
    cx.issue("copy", fields["error"].cols(3, 3), rotation)
    for start, vector in ((0, offset), (6, linear), (9, delta.cols(3, 3))):
        local = _math.emit_rotate(cx, vector, inverse)
        cx.issue("copy", fields["error"].cols(start, 3), local)
        cx.release(local)
    _math._release(cx, offset, linear, delta, inverse, rotation)


def emit(cx, model, constants):
    fields = cx.fields
    _errors(cx)
    duration, integral, peak = (fields[name] for name in _HISTORY)
    zero = cx.binary("fill", duration, 0.)
    for tile in (duration, integral, peak):
        for col in range(tile.shape[1]):
            cx.issue("copy_if", tile.cols(col), zero, fields["reset"])
    weight = cx.select(fields["valid"], fields["dt"], 0.)
    active = cx.binary("greater", weight, zero)
    cx.issue("add", duration, duration, weight)
    sample = _masked(cx, active, fields["error"])
    magnitude = cx.binary("abs", sample)
    larger = cx.binary("greater", magnitude, peak)
    cx.issue("copy_if", peak, magnitude, larger)
    _math._release(cx, magnitude, larger)
    cx.issue("mul", sample, sample, sample)
    weighted = _math._scale(cx, weight, sample)
    cx.issue("add", integral, integral, weighted)
    _math._release(cx, active, sample, weighted, weight)
    positive = cx.binary("greater", duration, zero)
    safe = cx.select(positive, duration, 1.)
    inverse = emit_recip(cx, safe)
    mean = _math._scale(cx, inverse, integral)
    empty = cx.binary("le", mean, 0.)
    divisor = cx.binary("copy", mean)
    one = cx.binary("fill", mean, 1.)
    cx.issue("copy_if", divisor, one, empty)
    root = emit_rsqrt(cx, divisor)
    cx.issue("mul", fields["rms"], mean, root)
    _math._release(cx, zero, positive, safe, inverse, mean, empty, one, divisor, root)


def build(m=None, G=1) -> _conv.Kernel:
    cx = _conv.Context(G)
    for name, width in zip(BINDING.reads + ("error", "rms"), _WIDTHS, strict=True):
        cx.fields[name] = cx.temp(1, width, nl.int32 if name in ("valid", "reset") else nl.float32)
    emit(cx, m, ())
    shapes, ops, dtypes = tuple(cx.shapes), tuple(cx.ops), tuple(cx.dtypes)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, velocity, target_xpos, target_xquat, target_velocity, dt, valid, reset,
               duration, squared_integral, max_abs):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (xpos, xquat, velocity, target_xpos, target_xquat, target_velocity, dt, valid, reset,
                  duration, squared_integral, max_abs)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = (np.float32,) * 7 + (np.int32,) * 2 + (np.float32,) * 3
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)
