"""Query solved fixed-slot contact and constraint fields without changing the frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_report",
    summary="Report the solved contacts of a frame with world forces and signed net forces per geometry.",
    reference=("run",),
    kernel=("build", "execute_ops", "emit"),
    static=("STAGES", "BINDING", "ContactReport", "query", "outputs"),
    host=("contact_report",),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="host",
)
