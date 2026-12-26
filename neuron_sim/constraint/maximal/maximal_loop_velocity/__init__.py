"""Frozen-pose point constraints with sequential shared-body velocity commits."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_loop_velocity",
    summary="Frozen-pose point constraints with sequential shared-body velocity commits.",
    reference=("LoopVelocityResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
