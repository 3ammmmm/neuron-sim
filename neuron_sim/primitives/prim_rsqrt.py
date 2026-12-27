"""Inline reciprocal square root and three-component normalization."""

import nki

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.conv import unary_kernel
from neuron_sim.primitives.prim_recip import _refined, _table_domain
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="prim_rsqrt",
    summary="Inline reciprocal square root and three-component normalization on resident float32 tiles.",
    reference=(),
    kernel=("build", "BINDING", "emit_rsqrt", "emit_normalize3"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding("prim_rsqrt", ("x",), ("rsqrt",))
_MIN_NONTINY_SUM = float.fromhex("0x1.4484bep-100")


def emit_rsqrt(cx, x, *, seed=None, steps=2, exact=False):
    """1 / sqrt(x). By default the Scalar-engine table seeds ``steps`` Newton steps, with the GpSimd-engine rsqrt
    outside [2**-64, 2**64]. ``exact=True`` takes the GpSimd-engine rsqrt everywhere: measured on Trainium2 it is
    within 1 ulp and correctly rounded for 85% of random inputs and for perfect squares such as 25 and 100, where
    the table plus two Newton steps is 1 ulp off (74% correctly rounded)."""
    if exact:
        if seed is not None:
            raise ValueError("exact=True takes no seed")
        return cx.binary("rsqrt_exact", x)
    mask = _table_domain(cx, x, 2.**-64, 2.**64)
    return _refined(cx, x, mask, "rsqrt", seed, steps)


def build(m=None, G=1, *, rows=1, width=1, seed=None, steps=2):
    return unary_kernel(m, BINDING, nki.jit, emit_rsqrt, G, rows, width, seed, steps)


def emit_normalize3(cx, v):
    if v.shape[1] != 3:
        raise ValueError("normalize3 needs three columns")
    squares = cx.binary("mul", v, v)
    total = cx.binary("add", squares.cols(0), squares.cols(1))
    cx.issue("add", total, total, squares.cols(2))
    cx.release(squares)
    zero = cx.binary("lt", total, 2.**-149)
    one = cx.binary("fill", total, 1.)
    safe = cx.select(zero, one, total)
    cx.release(zero)
    cx.release(one)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    finite = cx.binary("lt", total, float("inf"))
    factor = cx.select(finite, inverse, 1.)
    length = cx.binary("mul", total, factor)
    cx.release(factor)
    cx.release(finite)
    tiny = cx.binary("lt", total, _MIN_NONTINY_SUM)
    cx.release(total)
    unit = cx.temp(*v.shape)
    fallback = cx.temp(*length.shape)
    for col in range(3):
        output = unit.cols(col)
        cx.issue("mul", output, v.cols(col), inverse)
        cx.issue("fill", fallback, fallback, float(col == 0))
        cx.issue("copy_if", output, fallback, tiny)
    cx.release(tiny)
    cx.release(fallback)
    cx.release(inverse)
    return unit, length
