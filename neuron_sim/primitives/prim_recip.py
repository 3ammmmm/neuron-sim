"""Inline reciprocal and guarded division on resident float32 tiles."""

import nki

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.conv import unary_kernel
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="prim_recip",
    summary="Inline reciprocal and guarded division on resident float32 tiles.",
    reference=(),
    kernel=("build", "BINDING", "emit_recip", "emit_recip_or", "emit_div", "emit_div_rounded"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding("prim_recip", ("x",), ("recip",))


def _table_domain(cx, magnitude, lower, upper):
    low_ok = cx.binary("ge", magnitude, lower)
    high_ok = cx.binary("lt", magnitude, upper)
    cx.issue("mul", low_ok, low_ok, high_ok)
    cx.release(high_ok)
    return low_ok


def _refined(cx, x, mask, kind, seed, steps):
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a nonnegative build-time integer")
    safe = cx.select(mask, x, 1.)
    value = cx.binary(kind + "_lut", safe) if seed is None else seed(cx, safe)
    for _ in range(steps):
        product = cx.binary("mul", safe, value)
        if kind == "rsqrt":
            cx.issue("mul", product, product, value)
        cx.issue(kind + "_step", product, product, 2. if kind == "recip" else 1.5)
        cx.issue("mul", value, value, product)
        cx.release(product)
    cx.release(safe)
    result = cx.binary(kind + "_exact", x)
    cx.issue("copy_if", result, value, mask)
    cx.release(value)
    cx.release(mask)
    return result


def emit_recip(cx, x, *, seed=None, steps=1, exact=False):
    """1 / x. By default the Scalar-engine table seeds ``steps`` Newton steps, with the Vector-engine reciprocal
    outside [2**-40, 2**40]. ``exact=True`` takes the Vector-engine reciprocal everywhere: on Trainium2 it is
    correctly rounded (0 ulp on random and power-of-two inputs), while the table plus one Newton step is 1 to 2 ulp
    off, a power of two included (1 / 0.25 reads 3.9999998); the NKI simulator gives the same correctly rounded
    value either way."""
    if exact:
        if seed is not None:
            raise ValueError("exact=True takes no seed")
        return cx.binary("recip_exact", x)
    magnitude = cx.binary("abs", x)
    mask = _table_domain(cx, magnitude, 2.**-40, 2.**40)
    cx.release(magnitude)
    return _refined(cx, x, mask, "recip", seed, steps)


def build(m=None, G=1, *, rows=1, width=1, seed=None, steps=1):
    return unary_kernel(m, BINDING, nki.jit, emit_recip, G, rows, width, seed, steps)


def emit_recip_or(cx, x, mask, fill, **options):
    safe = cx.select(mask, x, 1.)
    inverse = emit_recip(cx, safe, **options)
    cx.release(safe)
    result = cx.select(mask, inverse, fill)
    cx.release(inverse)
    return result


def emit_div(cx, a, b, **options):
    magnitude = cx.binary("abs", b)
    subnormal = cx.binary("lt", magnitude, 2.**-126)
    cx.release(magnitude)
    large = cx.binary("fill", b, 2.**24)
    scale = cx.select(subnormal, large, 1.)
    cx.release(large)
    cx.release(subnormal)
    denominator = cx.binary("mul", b, scale)
    numerator = cx.binary("mul", a, scale)
    cx.release(scale)
    inverse = emit_recip(cx, denominator, **options)
    cx.release(denominator)
    result = cx.binary("mul", numerator, inverse)
    cx.release(numerator)
    cx.release(inverse)
    return result


def emit_div_rounded(cx, a, b, **options):
    """``emit_div`` followed by one residual correction, ``q + (a - q * b) / b``.

    On the chip the reciprocal table and its refinement leave ``a * (1 / b)`` an ulp from ``a / b`` even where
    the quotient is exact (27 / 3 comes out 8.999999); the correction brings such quotients to the value float32
    division gives. It is applied where ``q`` is finite and ``b`` is a normal number; elsewhere (``b`` zero,
    subnormal, infinite or NaN) the result is ``emit_div``'s.
    """
    quotient = emit_div(cx, a, b, **options)
    product = cx.binary("mul", quotient, b)
    residual = cx.binary("sub", a, product)
    cx.release(product)
    step = emit_div(cx, residual, b, **options)
    cx.release(residual)
    corrected = cx.binary("add", quotient, step)
    cx.release(step)
    magnitude = cx.binary("abs", quotient)
    finite = cx.binary("lt", magnitude, 3.4028234663852886e38)
    cx.issue("abs", magnitude, b)
    normal = cx.binary("ge", magnitude, 2.**-126)
    cx.release(magnitude)
    cx.issue("mul", finite, finite, normal)
    cx.release(normal)
    cx.issue("copy_if", quotient, corrected, finite)
    cx.release(corrected)
    cx.release(finite)
    return quotient
