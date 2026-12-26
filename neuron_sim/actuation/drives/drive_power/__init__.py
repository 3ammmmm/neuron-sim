"""Shared mechanical power budgets for a batched transmission."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_power",
    summary="Bidirectional mechanical power limits for groups of transmission channels.",
    reference=("PowerResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
