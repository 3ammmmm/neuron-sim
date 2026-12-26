"""Ordered nonlinear projection of COM-relative point constraints."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_position_projection",
    summary="Ordered nonlinear projection of COM-relative point constraints.",
    reference=("PositionProjectionResult", "run"),
    kernel=("build", "BINDING", "PositionProjectionResult", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
