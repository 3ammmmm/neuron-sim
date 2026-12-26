"""Elementwise trigonometry and exp on the caller's resident float32 tiles."""

from math import pi, tau

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="prim_trig",
    summary="Elementwise sine, cosine, arctangent, arccosine and exponential on resident float32 tiles.",
    reference=(),
    kernel=("build", "emit_sincos", "emit_atan2", "emit_acos", "emit_exp", "BINDING"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

_TURN_DIGITS = (
    (14363, 1.291311337704563e-05), (7096, 3.269092667000178e-06),
    (9884, -8.570298954425781e-06), (16039, -1.195440668536885e-05),
    (-1473, -1.065632367113425e-05), (-5382, 7.46855897735885e-06),
    (1259, -6.860816787993795e-07), (16261, -2.506075087124217e-06),
    (9536, -1.467253197055517e-05), (677, 7.572079953240019e-06),
    (-14205, -1.081846691180375e-05), (-13879, -1.494342083022189e-05),
    (-4662, -6.614883662911023e-06), (12398, -6.463141025050434e-06),
    (-8400, 1.308777520595683e-05),
)


def _round_small(cx, value):
    rounded = cx.binary("offset", value, 12582912.)
    cx.issue("offset", rounded, rounded, -12582912.)
    return rounded


def _shift_if(cx, value, compare, threshold, shift):
    mask = cx.binary(compare, value, threshold)
    candidate = cx.binary("offset", value, shift)
    cx.issue("copy_if", value, candidate, mask)
    cx.release(candidate)
    cx.release(mask)


def _reduce_angle(cx, rest):
    """Leave a small residual in rest and return its removed quarter turns."""
    high = cx.binary("fill", rest, 0.)
    low = cx.binary("fill", rest, 0.)
    for shift, (upper, lower) in zip(range(120, 0, -8), _TURN_DIGITS, strict=True):
        scaled = cx.binary("scale", rest, 2.**-shift)
        digit = _round_small(cx, scaled)
        cx.release(scaled)
        if shift == 120:
            _shift_if(cx, digit, "ge", 256., -1.)
        term = cx.binary("scale", digit, 2.**shift)
        cx.issue("sub", rest, rest, term)
        cx.issue("scale", term, digit, upper)
        cx.issue("add", high, high, term)
        cx.issue("scale", term, digit, lower)
        cx.issue("add", low, low, term)
        cx.release(term)
        cx.release(digit)
    cx.issue("scale", high, high, 2.**-13)
    quadrant = _round_small(cx, high)
    cx.issue("sub", high, high, quadrant)
    cx.issue("scale", low, low, 4.)
    cx.issue("add", low, low, high)
    cx.release(high)
    cx.issue("scale", low, low, pi / 2)
    turns = cx.binary("scale", rest, 4. / tau)
    whole = _round_small(cx, turns)
    cx.release(turns)
    for part in (1.5703125, pi / 2 - 1.5703125):
        term = cx.binary("scale", whole, part)
        cx.issue("sub", rest, rest, term)
        cx.release(term)
    cx.issue("add", quadrant, quadrant, whole)
    cx.release(whole)
    cx.issue("add", rest, rest, low)
    cx.release(low)
    return quadrant


def _flip_if_negative(cx, value, source):
    sign = cx.binary("signbit", source)
    _flip_if(cx, value, sign)
    cx.release(sign)


def _flip_if(cx, value, sign):
    flipped = cx.binary("neg", value)
    cx.issue("copy_if", value, flipped, sign)
    cx.release(flipped)


def emit_sincos(cx, x):
    magnitude = cx.binary("abs", x)
    finite = cx.binary("lt", magnitude, float("inf"))
    rest = cx.select(finite, magnitude, 0.)
    quadrant = _reduce_angle(cx, rest)
    local_sin = cx.binary("sin", rest)
    phase = cx.binary("abs", rest)
    cx.release(rest)
    cx.issue("neg", phase, phase)
    cx.issue("offset", phase, phase, pi / 2)
    local_cos = cx.binary("sin", phase)
    cx.release(phase)
    cx.issue("offset", quadrant, quadrant, 12582912.)
    odd = cx.binary("mask_bits", quadrant, 1)
    sine = cx.select(odd, local_cos, local_sin)
    cosine = cx.select(odd, local_sin, local_cos)
    cx.release(odd)
    cx.release(local_sin)
    cx.release(local_cos)
    for value in (sine, cosine):
        mask = cx.binary("mask_bits", quadrant, 2)
        _flip_if(cx, value, mask)
        cx.release(mask)
        if value is sine:
            cx.issue("offset", quadrant, quadrant, 1.)
    cx.release(quadrant)
    _flip_if_negative(cx, sine, x)
    tiny = cx.binary("lt", magnitude, 2.**-12)
    cx.issue("copy_if", sine, x, tiny)
    cx.release(tiny)
    cx.release(magnitude)
    results = tuple(cx.select(finite, value, float("nan")) for value in (sine, cosine))
    cx.release(sine)
    cx.release(cosine)
    cx.release(finite)
    return results


def emit_atan2(cx, y, x):
    vertical = cx.binary("abs", y)
    horizontal = cx.binary("abs", x)
    steep = cx.binary("greater", vertical, horizontal)
    small = cx.select(steep, horizontal, vertical)
    large = cx.select(steep, vertical, horizontal)
    cx.release(horizontal)
    cx.release(vertical)
    huge = cx.binary("ge", large, 2.**125)
    for value in (small, large):
        scaled = cx.binary("scale", value, 2.**-24)
        cx.issue("copy_if", value, scaled, huge)
        cx.release(scaled)
    cx.release(huge)
    infinite = cx.binary("ge", large, float("inf"))
    both = cx.binary("ge", small, float("inf"))
    cx.issue("copy_if", small, both, infinite)
    cx.release(both)
    one = cx.binary("fill", large, 1.)
    zero = cx.binary("le", large, 0.)
    cx.issue("copy_if", large, one, zero)
    cx.issue("copy_if", large, one, infinite)
    cx.release(one)
    cx.release(zero)
    cx.release(infinite)
    ratio = emit_div(cx, small, large)
    cx.release(large)
    cx.release(small)
    angle = cx.binary("arctan", ratio)
    tiny = cx.binary("lt", ratio, 2.**-12)
    cx.issue("copy_if", angle, ratio, tiny)
    cx.release(tiny)
    cx.release(ratio)
    negative = cx.binary("signbit", x)
    for mask, offset in ((steep, pi / 2), (negative, pi)):
        reflected = cx.binary("neg", angle)
        cx.issue("offset", reflected, reflected, offset)
        cx.issue("copy_if", angle, reflected, mask)
        cx.release(reflected)
        cx.release(mask)
    _flip_if_negative(cx, angle, y)
    for source in (x, y):
        valid = cx.binary("le", source, float("inf"))
        result = cx.select(valid, angle, float("nan"))
        cx.release(valid)
        cx.release(angle)
        angle = result
    return angle


def emit_acos(cx, x):
    clamped = cx.binary("copy", x)
    for op, limit in (("le", -1.), ("ge", 1.)):
        mask = cx.binary(op, x, limit)
        endpoint = cx.binary("fill", x, limit)
        cx.issue("copy_if", clamped, endpoint, mask)
        cx.release(endpoint)
        cx.release(mask)
    plus = cx.binary("offset", clamped, 1.)
    product = cx.binary("neg", clamped)
    cx.issue("offset", product, product, 1.)
    cx.issue("mul", product, product, plus)
    cx.release(plus)
    positive = cx.binary("ge", product, 2.**-149)
    safe = cx.select(positive, product, 1.)
    cx.release(positive)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue("mul", product, product, inverse)
    cx.release(inverse)
    angle = emit_atan2(cx, product, clamped)
    cx.release(product)
    cx.release(clamped)
    return angle


def emit_exp(cx, x):
    tail = cx.binary("lt", x, -80.)
    half = cx.binary("scale", x, 0.5)
    arg = cx.select(tail, half, x)
    cx.release(half)
    value = cx.binary("exp", arg)
    cx.release(arg)
    factor = cx.select(tail, value, 1.)
    cx.release(tail)
    cx.issue("mul", value, value, factor)
    cx.release(factor)
    return value


BINDING = Binding("prim_trig", ("x",), ("sin", "cos"))


def build(m=None, G=1, *, rows=1, width=1):
    """Standalone sincos probe, not a physics segment."""
    if m is not None:
        return m.cache((__name__, G, rows, width), lambda: build(None, G, rows=rows, width=width))
    cx = Context(G)
    source = cx.temp(rows, width)
    indices = tuple(tile.slot for tile in emit_sincos(cx, source))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions["DMA"] += 3

    @nki.jit
    def kernel(data):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=data)
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel, (shapes[0],))
