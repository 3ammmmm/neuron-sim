"""Closest ellipsoid surface point to an exterior sphere center, in world coordinates."""

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math.kernel import emit_mat_t_vec, emit_mat_vec
from neuron_sim.primitives.prim_recip import emit_recip

OPERATOR = Operator(
    name="ellipsoid_external_witness",
    summary="Closest ellipsoid surface point to an exterior sphere center, by interval bisection.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def _inv_shifted(cx, squared, shift):
    denominator = cx.temp(*squared.shape)
    for axis in range(3):
        cx.issue('add', denominator.cols(axis), squared.cols(axis), shift)
    inverse = emit_recip(cx, denominator)
    cx.release(denominator)
    return inverse


def emit(cx, size, sphere_pos, ellipsoid_pos, ellipsoid_mat):
    """Borrow [P,G,N,3/3/3/9] tiles; return one owned [P,G,N,3] witness.

    For local center p and semiaxes a, ||a*p/(a²+t)|| decreases to 1.
    The positive root lies in [0, sum(abs(a*p))]. Each masked update
    chooses the lower endpoint of a half interval of known width.
    """
    delta = cx.binary('sub', sphere_pos, ellipsoid_pos)
    local = emit_mat_t_vec(cx, ellipsoid_mat, delta)
    cx.release(delta)
    squared = cx.binary('mul', size, size)
    numerator = cx.binary('mul', size, local)
    magnitude = cx.binary('abs', numerator)
    width = cx.temp(size.shape[0], 1)
    cx.issue('sum_cols', width, magnitude)
    cx.release(magnitude)
    lower = cx.binary('fill', width, 0.)
    for _ in range(20):
        cx.issue('scale', width, width, .5)
        middle = cx.binary('add', lower, width)
        scaled = _inv_shifted(cx, squared, middle)
        cx.issue('mul', scaled, scaled, numerator)
        cx.issue('mul', scaled, scaled, scaled)
        level = cx.temp(*lower.shape)
        cx.issue('sum_cols', level, scaled)
        cx.release(scaled)
        cx.issue('ge', level, level, 1.)
        cx.issue('copy_if', lower, middle, level)
        cx.release(level)
        cx.release(middle)
    cx.release(numerator)
    cx.issue('scale', width, width, .5)
    cx.issue('add', lower, lower, width)
    cx.release(width)
    ratio = _inv_shifted(cx, squared, lower)
    cx.release(lower)
    cx.issue('mul', ratio, squared, ratio)
    cx.release(squared)
    cx.issue('mul', local, local, ratio)
    cx.release(ratio)
    world = emit_mat_vec(cx, ellipsoid_mat, local)
    cx.release(local)
    cx.issue('add', world, world, ellipsoid_pos)
    return world
