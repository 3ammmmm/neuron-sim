"""Rate-limited position references for implicit transmission PD."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_target_shaping",
    summary="Rate and acceleration limited position references followed by implicit transmission feedback.",
    reference=("StepResult", "step"),
    kernel=("build", "BINDING", "StepResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
