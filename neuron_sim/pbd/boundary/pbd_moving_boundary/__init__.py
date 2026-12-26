"""Unilateral XPBD projection against prescribed translating planes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_moving_boundary",
    summary="Ordered unilateral XPBD sweeps with friction against planes that translate during the step.",
    reference=("MovingBoundaryStep", "pbd_moving_boundary"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
