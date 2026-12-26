"""Two-axis TGS friction impulse update."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_friction_update",
    summary="Update the two-axis TGS friction impulse and project it onto the friction disk.",
    reference=("tgs_friction_update",),
    kernel=("build", "BINDING", "emit", "tgs_friction_update"),
    static=(),
    host=(),
    device_entry="tgs_friction_update",
    status="chip",
    internal=False,
)
