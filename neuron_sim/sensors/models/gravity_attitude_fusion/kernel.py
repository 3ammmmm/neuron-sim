"""Batched gyro prediction and gravity feedback on resident NKI tiles."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "gravity_attitude_fusion",
    ("quat", "bias", "gyro", "specific_force", "gravity", "dt", "gyro_valid", "force_valid", "reset",
     "kp", "ki", "bias_limit"),
    ("quat", "bias", "innovation", "weight", "gyro_used", "gravity_used"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes[2:])
_MASKS = ("gyro_valid", "force_valid", "reset", "gyro_used", "gravity_used")
_WIDTH = {"quat": 4, "bias": 3, "gyro": 3, "specific_force": 3, "gravity": 3}


class GravityAttitudeResult(NamedTuple):
    quat: np.ndarray
    bias: np.ndarray
    innovation: np.ndarray
    weight: np.ndarray
    gyro_used: np.ndarray
    gravity_used: np.ndarray


def _choose(cx, mask, value, other=0.):
    result = cx.binary("copy", other) if isinstance(other, _conv.Tile) else cx.binary("fill", value, other)
    for col in range(value.shape[1]):
        cx.issue("copy_if", result.cols(col), value.cols(col), mask)
    return result


def _available(cx, active, valid, *vectors):
    mask = cx.select(valid, active, 0.)
    for vector in vectors:
        exponent = cx.binary("mask_bits", vector, 0x7f800000)
        finite = cx.binary("lt", exponent, float("inf"))
        for col in range(3):
            cx.issue("mul", mask, mask, finite.cols(col))
        _math._release(cx, exponent, finite)
    return mask


def _integrate(cx, quat, rate, dt):
    raw = _math.emit_quat_integrate(cx, quat, rate, dt)
    result = _math._normalize_quat(cx, raw)
    cx.release(raw)
    return result


def _gravity(cx, predicted, available, zero):
    force = _choose(cx, available, cx.fields["specific_force"])
    gravity = _choose(cx, available, cx.fields["gravity"])
    cx.issue("neg", gravity, gravity)
    measured, strength = emit_normalize3(cx, force)
    up, magnitude = emit_normalize3(cx, gravity)
    _math._release(cx, force, gravity)
    usable = cx.binary("ge", magnitude, 1e-15)
    strong = cx.binary("ge", strength, 1e-15)
    cx.issue("mul", usable, usable, strong)
    inverse = emit_recip_or(cx, magnitude, usable, 0.)
    deviation = cx.binary("mul", strength, inverse)
    cx.issue("offset", deviation, deviation, -1.)
    cx.issue("abs", deviation, deviation)
    cx.issue("scale", deviation, deviation, -2.)
    candidate = cx.binary("offset", deviation, 1.)
    positive = cx.binary("greater", candidate, zero)
    cx.issue("mul", usable, usable, positive)
    weight = cx.select(usable, candidate, 0.)
    _math._release(cx, magnitude, strength, strong, inverse, deviation, candidate, positive)
    inverse_quat = _math.emit_quat_inv(cx, predicted)
    expected = _math.emit_rotate(cx, up, inverse_quat)
    cross = _math.emit_cross(cx, measured, expected)
    innovation = _choose(cx, usable, cross)
    _math._release(cx, inverse_quat, expected, measured, up, cross)
    return innovation, weight, usable


def _bounded_update(cx, bias, delta, limit):
    lower = cx.binary("neg", limit)
    negative = cx.binary("lt", delta, 0.)
    opposite = cx.binary("neg", bias)
    signed = cx.select(negative, opposite, bias)
    bounds = _math._join(cx, limit, limit, limit)
    room = cx.binary("sub", bounds, signed)
    _math._release(cx, negative, opposite, signed, bounds)
    size = cx.binary("abs", delta)
    exceeds = cx.binary("greater", size, room)
    inverse = emit_recip_or(cx, size, exceeds, 0.)
    ratio = cx.binary("mul", room, inverse)
    ratios = cx.select(exceeds, ratio, 1.)
    _math._release(cx, room, size, exceeds, inverse, ratio)
    scale = cx.temp(1, 1)
    cx.issue("min_cols", scale, ratios)
    result = _math.emit_scale_add(cx, bias, scale, delta)
    for col in range(3):
        value = result.cols(col)
        outside = cx.binary("greater", value, limit)
        cx.issue("copy_if", value, limit, outside)
        cx.issue("greater", outside, lower, value)
        cx.issue("copy_if", value, lower, outside)
        cx.release(outside)
    _math._release(cx, lower, ratios, scale)
    return result


def _continuous(cx, quat, corrected, rate, correction, active):
    """Use the float32 squared-norm cutoffs for abs(sqrt(norm2) - 1) > eps."""
    product = cx.binary("mul", corrected, quat)
    dot = cx.temp(1, 1)
    cx.issue("sum_cols", dot, product)
    flip = cx.binary("lt", dot, 0.)
    opposite = cx.binary("neg", corrected)
    nearest = _choose(cx, flip, opposite, corrected)
    _math._release(cx, flip, opposite)
    cx.issue("mul", product, quat, quat)
    cx.issue("sum_cols", dot, product)
    eps = 2.**-23
    drift = cx.binary("ge", dot, 1. + 4 * eps)
    short = cx.binary("lt", dot, 1. - 2 * eps)
    cx.issue("add", drift, drift, short)
    cx.release(short)
    cx.issue("mul", drift, drift, active)
    speed = cx.binary("abs", rate)
    feedback = cx.binary("abs", correction)
    cx.issue("add", speed, speed, feedback)
    cx.issue("sum_cols", dot, speed)
    cx.issue("add", dot, dot, drift)
    idle = cx.binary("le", dot, 0.)
    result = _choose(cx, idle, quat, nearest)
    _math._release(cx, product, dot, nearest, drift, speed, feedback, idle)
    return result


def emit(cx):
    fields = cx.fields
    dt = fields["dt"]
    zero = cx.binary("fill", dt, 0.)
    active = cx.binary("greater", dt, zero)
    keep = cx.binary("lt", fields["reset"], 1)
    bias = _choose(cx, keep, fields["bias"])
    identity = cx.binary("fill", fields["quat"], 0.)
    cx.issue("fill", identity.cols(0), identity.cols(0), 1.)
    quat = _choose(cx, keep, fields["quat"], identity)
    _math._release(cx, keep, identity)
    gyro_used = _available(cx, active, fields["gyro_valid"], fields["gyro"])
    rate = _choose(cx, gyro_used, fields["gyro"], bias)
    cx.issue("sub", rate, rate, bias)
    predicted = _integrate(cx, quat, rate, dt)
    available = _available(cx, active, fields["force_valid"], fields["specific_force"], fields["gravity"])
    innovation, weight, gravity_used = _gravity(cx, predicted, available, zero)
    feedback = _math._scale(cx, weight, innovation)
    correction = _math._scale(cx, fields["kp"], feedback)
    corrected = _integrate(cx, predicted, correction, dt)
    result = _continuous(cx, quat, corrected, rate, correction, active)
    _math._release(cx, available, active, predicted, corrected, quat, rate, correction)
    gain = cx.select(gyro_used, fields["ki"], 0.)
    cx.issue("mul", gain, gain, dt)
    cx.issue("neg", gain, gain)
    delta = _math._scale(cx, gain, feedback)
    updated = _bounded_update(cx, bias, delta, fields["bias_limit"])
    _math._release(cx, bias, gain, feedback, delta)
    flags = (cx.temp(1, 1, nl.int32), cx.temp(1, 1, nl.int32))
    for flag, used in zip(flags, (gyro_used, gravity_used), strict=True):
        cx.issue("greater", flag, used, zero)
    _math._release(cx, gyro_used, gravity_used, zero)
    return result, updated, innovation, weight, *flags


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(1, _WIDTH.get(name, 1), nl.int32 if name in _MASKS else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions["DMA"] = count + len(outputs)

    @nki.jit
    def kernel(quat, bias, gyro, specific_force, gravity, dt, gyro_valid, force_valid, reset, kp, ki, bias_limit):
        inputs = (quat, bias, gyro, specific_force, gravity, dt, gyro_valid, force_valid, reset, kp, ki, bias_limit)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], tuple(np.dtype(kind) for kind in types[:count]))


def bind(quat, bias, gyro, specific_force, gravity, dt, *, gyro_valid=None, force_valid=None, reset=None,
         kp=2., ki=.1, bias_limit=1.):
    count = len(quat)
    fields = dict(quat=quat, bias=bias, gyro=gyro, specific_force=specific_force, gravity=gravity)
    for name, value in fields.items():
        if value.shape != (count, _WIDTH[name]) or value.dtype != np.float32:
            raise ValueError(f"Invalid float32 batch for {name}")
    for name, value in (("gyro_valid", gyro_valid), ("force_valid", force_valid), ("reset", reset)):
        mask = np.full(count, name != "reset", bool) if value is None else np.asarray(value)
        if mask.shape != (count,) or mask.dtype != bool:
            raise ValueError(f"Expected boolean vector for {name}")
        fields[name] = mask
    for name, value in (("dt", dt), ("kp", kp), ("ki", ki), ("bias_limit", bias_limit)):
        scalar = np.asarray(value, np.float32)
        valid_shape = scalar.ndim == 0 or (name == "dt" and scalar.shape == (count,))
        if not valid_shape or not np.all(np.isfinite(scalar) & (scalar >= 0)):
            raise ValueError(f"Invalid {name}")
        fields[name] = np.broadcast_to(scalar, (count,))
    return _Data(count, np.float32, **fields, innovation=np.empty_like(bias), weight=np.empty(count, np.float32),
                 gyro_used=np.empty(count, bool), gravity_used=np.empty(count, bool))


def unpack(data):
    return GravityAttitudeResult(*(getattr(data, name) for name in BINDING.writes))


def gravity_attitude_fusion(*args, **kwargs):
    return unpack(build().simulate(bind(*args, **kwargs)))
