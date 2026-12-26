"""Fused bounded drum motion, unilateral projection and signed drive work."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_winch",
    summary="Fused bounded drum motion, unilateral projection and signed drive work.",
    reference=("CableWinch", "run"),
    kernel=("build", "CableWinch", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
