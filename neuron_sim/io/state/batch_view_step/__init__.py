"""Versioned state publication and Cartesian joint, body and contact batch views."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="batch_view_step",
    summary="Publish versioned state rows and read Cartesian joint, body and contact views from them.",
    reference=("StateSnapshot", "batch_view_step"),
    kernel=("build", "emit", "StateSnapshot", "batch_view_step"),
    static=("STAGES", "VERSION", "BODY_FIELDS", "CONTACT_FIELDS", "STATE_AXES", "VIEW_AXES", "BINDING"),
    host=(),
    device_entry="batch_view_step",
    status="chip",
    internal=True,
)
