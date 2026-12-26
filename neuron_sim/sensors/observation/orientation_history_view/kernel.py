"""Device reconstruction of shortest arcs between located orientation samples."""

from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding, make_data_class

BINDING = Binding("orientation_history_view", ("quat0", "quat1", "fraction", "dt", "mask"),
                  ("quat", "delta_quat", "angvel_world", "angvel_local", "valid"))
_Data = make_data_class(BINDING.reads + BINDING.writes)


class OrientationHistoryView(NamedTuple):
    quat: np.ndarray
    delta_quat: np.ndarray
    angvel_world: np.ndarray
    angvel_local: np.ndarray
    valid: np.ndarray


def _overwrite(cx, dst, src, mask):
    for col in range(dst.shape[1]):
        cx.issue("copy_if", dst.cols(col), src.cols(col), mask)


def _require(cx, valid, condition):
    cx.issue("mul", valid, valid, condition)
    cx.release(condition)


def _finite(cx, valid, values):
    magnitude = cx.binary("mask_bits", values, 0x7fffffff)
    flags = cx.binary("lt", magnitude, float("inf"))
    good = cx.temp(values.shape[0], 1)
    cx.issue("min_cols", good, flags)
    _require(cx, valid, good)
    _math._release(cx, flags, magnitude)


def _divide(cx, vector, divisor):
    tiny = cx.binary("lt", divisor, 2.**-126)
    large = cx.binary("fill", divisor, 2.**24)
    factor = cx.select(tiny, large, 1.)
    scaled = _math._scale(cx, factor, vector)
    denominator = cx.binary("mul", divisor, factor)
    inverse = emit_recip(cx, denominator, seed=lambda ctx, arg: ctx.binary("recip_exact", arg), steps=0)
    result = _math._scale(cx, inverse, scaled)
    _math._release(cx, tiny, large, factor, scaled, denominator, inverse)
    return result


def _unit(cx, sample, valid):
    _finite(cx, valid, sample)
    clean = cx.binary("fill", sample, 0.)
    cx.issue("fill", clean.cols(0), clean.cols(0), 1.)
    _overwrite(cx, clean, sample, valid)
    negative = cx.binary("abs", clean)
    cx.issue("neg", negative, negative)
    peak = cx.temp(sample.shape[0], 1)
    cx.issue("min_cols", peak, negative)
    cx.issue("neg", peak, peak)
    _require(cx, valid, cx.binary("ge", peak, 2.**-149))
    safe = cx.select(valid, peak, 1.)
    zero = cx.binary("le", peak, 0.)
    cx.issue("copy_if", clean.cols(0), safe, zero)
    cx.release(zero)
    scaled = _divide(cx, clean, safe)
    _math._release(cx, negative, peak, clean, safe)
    square = cx.temp(sample.shape[0], 1)
    _math._products(cx, square, ((scaled.cols(col), scaled.cols(col)) for col in range(4)))
    inverse = emit_rsqrt(cx, square, seed=lambda ctx, arg: ctx.binary("rsqrt_exact", arg), steps=0)
    result = _math._scale(cx, inverse, scaled)
    _math._release(cx, scaled, square, inverse)
    return result


def _align(cx, end, delta):
    pivot = cx.binary("copy", delta.cols(3))
    for col in (2, 1, 0):
        magnitude = cx.binary("abs", delta.cols(col))
        nonzero = cx.binary("ge", magnitude, 2.**-149)
        cx.issue("copy_if", pivot, delta.cols(col), nonzero)
        _math._release(cx, magnitude, nonzero)
    flip = cx.binary("lt", pivot, 0.)
    for value in (end, delta):
        opposite = cx.binary("neg", value)
        _overwrite(cx, value, opposite, flip)
        cx.release(opposite)
    _math._release(cx, flip, pivot)


def _interpolate(cx, start, end, delta, weight):
    imag = delta.cols(1, 3)
    square = _math.emit_dot3(cx, imag, imag)
    small = cx.binary("le", square, 2.**-23)
    regular = cx.binary("lt", small, 1.)
    safe = cx.select(regular, square, 1.)
    inverse = emit_rsqrt(cx, safe)
    sine = cx.binary("mul", safe, inverse)
    half = emit_atan2(cx, sine, delta.cols(0))
    ratio = cx.binary("mul", half, inverse)
    scale = cx.select(regular, ratio, 1.)
    cx.issue("scale", scale, scale, 2.)
    _math._release(cx, square, ratio, regular, safe, sine)
    complement = cx.binary("fill", weight, 1.)
    cx.issue("sub", complement, complement, weight)
    parts = []
    for amount, sample in ((complement, start), (weight, end)):
        angle = cx.binary("mul", amount, half)
        coefficient = cx.binary("sin", angle)
        cx.issue("mul", coefficient, coefficient, inverse)
        cx.issue("copy_if", coefficient, amount, small)
        parts.append(_math._scale(cx, coefficient, sample))
        _math._release(cx, angle, coefficient)
    blend = cx.binary("add", *parts)
    _math._release(cx, *parts, inverse, half, complement, small)
    interp = _math._normalize_quat(cx, blend)
    cx.release(blend)
    difference = cx.binary("sub", start, end)
    cx.issue("abs", difference, difference)
    equal = cx.binary("le", difference, 0.)
    stationary = cx.temp(start.shape[0], 1)
    cx.issue("min_cols", stationary, equal)
    _overwrite(cx, interp, start, stationary)
    _math._release(cx, difference, equal, stationary)
    for op, threshold, sample in (("le", 0., start), ("ge", 1., end)):
        fixed = cx.binary(op, weight, threshold)
        _overwrite(cx, interp, sample, fixed)
        cx.release(fixed)
    return interp, scale


def emit(cx):
    fields = cx.fields
    valid = cx.binary("copy", fields["mask"])
    dt, fraction = fields["dt"], fields["fraction"]
    for value, op, limit in ((dt, "ge", 2.**-149), (dt, "lt", float("inf")),
                             (fraction, "ge", 0.), (fraction, "le", 1.)):
        _require(cx, valid, cx.binary(op, value, limit))
    start = _unit(cx, fields["quat0"], valid)
    end = _unit(cx, fields["quat1"], valid)
    weight = cx.select(valid, fraction, 0.)
    duration = cx.select(valid, dt, 1.)
    inverse = _math.emit_quat_inv(cx, start)
    raw = _math.emit_quat_mul(cx, end, inverse)
    _align(cx, end, raw)
    delta = _math._normalize_quat(cx, raw)
    local = _math.emit_quat_mul(cx, inverse, end)
    _math._release(cx, inverse, raw)
    interp, scale = _interpolate(cx, start, end, delta, weight)
    _math._release(cx, start, end, weight)
    vectors = [interp, delta]
    for rotation in (delta, local):
        displacement = _math._scale(cx, scale, rotation.cols(1, 3))
        rate = _divide(cx, displacement, duration)
        _finite(cx, valid, rate)
        vectors.append(rate)
        cx.release(displacement)
    for name, vector in zip(BINDING.writes[:-1], vectors, strict=True):
        dst = fields[name]
        cx.issue("fill", dst, dst, 0.)
        _overwrite(cx, dst, vector, valid)
    cx.issue("copy", fields["valid"], valid)
    _math._release(cx, valid, duration, scale, local, *vectors)


def build(m=None, G=1, *, rows=1):
    if m is not None:
        return m.cache((__name__, G, rows), lambda: build(G=G, rows=rows))
    if type(rows) is not int or rows < 1:
        raise ValueError("rows must be a positive integer")
    cx = _conv.Context(G)
    names = BINDING.reads + BINDING.writes
    for name, width in zip(names, (4, 4, 1, 1, 1, 4, 4, 3, 3, 1), strict=True):
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in ("mask", "valid") else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(names)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f"{cx.slot_bytes} bytes/partition")

    @nki.jit
    def kernel(quat0, quat1, fraction, dt, mask):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((quat0, quat1, fraction, dt, mask)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        outputs = []
        for index in range(5, 10):
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:5], (np.float32,) * 4 + (np.int32,))


def bind(quat0, quat1, fraction, dt, *, valid=None):
    quat0, quat1, fraction, dt = map(np.asarray, (quat0, quat1, fraction, dt))
    shape = fraction.shape
    if not shape or quat0.shape != (*shape, 4) or quat1.shape != quat0.shape or dt.shape != shape:
        raise ValueError("expected matching intervals with wxyz samples")
    if any(value.dtype != np.float32 for value in (quat0, quat1, fraction, dt)):
        raise ValueError("expected float32 inputs")
    mask = np.ones(shape, bool) if valid is None else np.asarray(valid)
    if mask.shape != shape or mask.dtype != np.bool_:
        raise ValueError("expected boolean interval mask")
    return _Data(shape[0], np.float32, quat0, quat1, fraction, dt, mask,
                 *(np.empty((*shape, width), np.float32) for width in (4, 4, 3, 3)), np.empty(shape, bool))


def orientation_history_view(quat0, quat1, fraction, dt, *, valid=None):
    data = bind(quat0, quat1, fraction, dt, valid=valid)
    rows = prod(data.fraction.shape[1:])
    result = build(rows=rows).simulate(data) if rows else data
    return OrientationHistoryView(*(getattr(result, name) for name in BINDING.writes))
