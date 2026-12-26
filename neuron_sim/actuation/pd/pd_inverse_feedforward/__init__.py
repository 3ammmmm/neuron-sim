"""Implicit joint PD with current-frame inverse dynamics feedforward."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_inverse_feedforward",
    summary="Implicit joint PD with current-frame inverse dynamics feedforward on dense inertias.",
    reference=("step",),
    kernel=("build", "BINDING", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
)
