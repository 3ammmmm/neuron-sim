"""One-step joint travel planning followed by coupled implicit PD."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_motion_envelope",
    summary="One-step joint travel planning inside a motion envelope, then coupled implicit PD.",
    reference=("StepResult", "step"),
    kernel=("build", "BINDING", "StepResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
