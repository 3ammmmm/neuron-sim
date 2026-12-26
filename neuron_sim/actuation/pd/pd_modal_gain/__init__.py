"""Directional inertia and implicit modal drives for a frozen task Jacobian."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_modal_gain",
    summary="Modal gain tuning from directional inertia and a coupled implicit task-space drive.",
    reference=("ModalResult", "step"),
    kernel=("build", "BINDING", "ModalResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
