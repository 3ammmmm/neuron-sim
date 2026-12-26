"""Read fixed-slot contact dimensions back in this frame's retained contact order."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_dim_to_dense",
    summary="Gather each retained record's slot dimension into a dense row with its retained count.",
    reference=("contact_dim_to_dense",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)
