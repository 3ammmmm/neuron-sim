"""Serial torsional drivetrain advanced by backward Euler."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_torsion_chain",
    summary="Backward Euler step of a serial torsional drivetrain with masked supports and segments.",
    reference=("TorsionChainResult", "step"),
    kernel=("build", "TorsionChainResult", "BINDING", "emit", "pack", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
