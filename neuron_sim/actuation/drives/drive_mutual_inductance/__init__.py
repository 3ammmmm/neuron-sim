"""Backward Euler for groups of magnetically coupled motor windings."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_mutual_inductance",
    summary="Backward Euler current step for groups of magnetically coupled motor windings.",
    reference=("WindingResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
