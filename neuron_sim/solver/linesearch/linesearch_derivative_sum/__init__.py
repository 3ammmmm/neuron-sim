"""Slope and curvature of one line-search candidate from mass and masked row parts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="linesearch_derivative_sum",
    summary="Sum mass and active-row derivatives of one line-search candidate per environment.",
    reference=("linesearch_derivative_sum",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)
