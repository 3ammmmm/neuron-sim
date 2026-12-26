"""Cubic rotation segments and implicit ball-joint tracking."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_rotation_curve",
    summary="Resident cubic rotation trajectory and coupled implicit ball drive.",
    reference=("RotationResult", "step"),
    kernel=("build", "BINDING", "RotationResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    reference_entry="step",
    status="simulator",
    internal=False,
)
