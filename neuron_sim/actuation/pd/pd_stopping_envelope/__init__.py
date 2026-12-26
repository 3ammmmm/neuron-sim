"""Directional stopping envelope for coupled implicit joint drives."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_stopping_envelope",
    summary="Directional stopping reserves shape joint targets before a coupled implicit PD step.",
    reference=("StepResult", "step"),
    kernel=("build", "BINDING", "StepResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
