"""Normal restitution targets for valid, enabled, closing contact slots."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="restitution_target",
    summary="Extra separation speed for valid, enabled, closing contact slots.",
    reference=("restitution_target",),
    kernel=("build", "BINDING", "emit", "restitution_target"),
    static=(),
    host=(),
    device_entry="restitution_target",
    status="chip",
    internal=False,
)
