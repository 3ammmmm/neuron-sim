"""Ball-joint reference shaping with angular limits in the fixed parent frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_rotation_slew",
    summary="Parent-frame ball reference slew with angular limits and local implicit feedback.",
    reference=("StepResult", "step"),
    kernel=("build", "BINDING", "StepResult", "bind", "step", "emit"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
