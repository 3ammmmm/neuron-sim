"""Causal multi-source position and velocity feedback for coupled implicit PD."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_async_measurement",
    summary="Causal multi-source sample selection fused with force-limited coupled implicit PD.",
    reference=("Samples", "History", "StepResult", "step"),
    kernel=("build", "Samples", "History", "StepResult", "Layout", "BINDING", "emit", "prepare", "result", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
