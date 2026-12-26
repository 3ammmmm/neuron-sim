"""Nearest subface of three supplied support pairs, and its witness points on both bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="convex_triangle_witness",
    summary="Nearest subface of three supplied support pairs and its witness points on both bodies.",
    reference=("triangle_witness",),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)
