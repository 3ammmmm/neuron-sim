"""Per-axis gain transitions for coupled implicit PD."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_gain_transition",
    summary="Per-axis gain transitions for coupled implicit PD, with decaying force matching.",
    reference=("History", "StepResult", "step"),
    kernel=("build", "History", "StepResult", "BINDING", "emit", "bind", "result", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
