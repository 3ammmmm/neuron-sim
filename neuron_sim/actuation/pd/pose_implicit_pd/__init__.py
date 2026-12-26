"""Coupled world-frame pose feedback for one frozen-Jacobian step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pose_implicit_pd",
    summary="World-frame pose drive, with one coupled six-axis solve per environment.",
    reference=("PoseResult", "step"),
    kernel=("build", "BINDING", "PoseResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    reference_entry="step",
    status="simulator",
    internal=False,
)
