"""Read fixed-slot inclusion margins back in this frame's original contact order."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_margin_to_dense",
    summary="Gather fixed-slot inclusion margins into each environment's original contact order with its count.",
    reference=("contact_margin_to_dense",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)
