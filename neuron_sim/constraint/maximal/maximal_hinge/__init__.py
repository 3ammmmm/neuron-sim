"""Batched five-row velocity projection for a maximal-coordinate hinge."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_hinge",
    summary="Batched five-row velocity projection for a maximal-coordinate hinge.",
    reference=("HingeResult", "run"),
    kernel=("build", "BINDING", "EPS", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
