"""Continuous quintic references for coupled implicit joint drives."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_replan",
    summary="Runtime quintic replanning followed by a coupled implicit joint drive.",
    reference=("State", "History", "StepResult", "step"),
    kernel=("build", "BINDING", "History", "StepResult", "emit", "bind", "unpack", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
