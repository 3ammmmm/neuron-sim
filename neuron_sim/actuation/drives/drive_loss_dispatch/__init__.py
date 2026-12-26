"""Minimum-loss dispatch on a shared shaft with unit moment arms."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_loss_dispatch",
    summary="Splits one shaft load among drives with convex loss tables at minimum total loss.",
    reference=("DispatchResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
