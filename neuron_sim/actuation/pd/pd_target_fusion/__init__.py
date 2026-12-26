"""Implicit Cartesian feedback from multiple observations of one task."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_target_fusion",
    summary="Implicit Cartesian PD feedback fused from a bank of weighted target observations.",
    reference=("FusionResult", "step"),
    kernel=("build", "BINDING", "FusionResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
