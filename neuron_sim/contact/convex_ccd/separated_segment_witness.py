# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched clamped line projection; inline SBUF tile operations.
"""Closest witnesses on a supplied difference-space segment."""

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip

OPERATOR = Operator(
    name="separated_segment_witness",
    summary="Closest witnesses on a supplied difference-space segment, emitted as SBUF tile operations.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def _blend(cx, endpoints, first, second):
    point = cx.temp(1, 3)
    for axis in range(3):
        component = point.cols(axis)
        cx.issue('mul', component, endpoints.rows(0, 1).cols(axis), first)
        term = cx.binary('mul', endpoints.rows(1, 1).cols(axis), second)
        cx.issue('add', component, component, term)
        cx.release(term)
    return point


def emit(cx, support1, support2):
    """Read two [P,G,2,3] tiles; return two caller-owned [P,G,1,3] witnesses."""
    if support1.shape != (2, 3) or support2.shape != (2, 3):
        raise ValueError('expected two matching xyz endpoints on each side')
    diff = cx.binary('sub', support1, support2)
    end = diff.rows(1, 1)
    direction = cx.binary('sub', end, diff.rows(0, 1))
    numerator = emit_dot3(cx, end, direction)
    norm2 = emit_dot3(cx, direction, direction)
    cx.release(direction)
    cx.release(diff)

    valid = cx.binary('ge', norm2, 1e-30)
    denominator = cx.select(valid, norm2, 1.)
    inverse = emit_recip(cx, denominator)
    cx.release(denominator)
    fraction = cx.binary('mul', numerator, inverse)
    cx.release(inverse)
    positive = cx.binary('ge', numerator, 0.)
    below = cx.binary('greater', norm2, numerator)
    cx.release(norm2)
    cx.release(numerator)
    clamped = cx.select(below, fraction, 1.)
    cx.release(below)
    cx.release(fraction)
    cx.issue('mul', valid, valid, positive)
    cx.release(positive)
    first = cx.select(valid, clamped, 0.)
    cx.release(valid)
    cx.release(clamped)
    second = cx.binary('recip_step', first, 1.)
    points = _blend(cx, support1, first, second), _blend(cx, support2, first, second)
    cx.release(first)
    cx.release(second)
    return points
