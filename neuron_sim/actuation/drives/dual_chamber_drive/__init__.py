"""Double-acting fluid drives with fixed-step pressure integration."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="dual_chamber_drive",
    summary="Double-acting fluid drives with fixed-step pressure integration of the two chambers.",
    reference=("DualChamberResult", "run"),
    kernel=("build", "DualChamberResult", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
