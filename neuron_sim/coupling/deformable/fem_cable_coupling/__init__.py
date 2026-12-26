"""Tension-only links from tetrahedral material points to cable nodes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_cable_coupling",
    summary="Tension-only links from tetrahedral material points to cable nodes, then one commit of both sides.",
    reference=("FemCableCoupling", "run"),
    kernel=("build", "FemCableCoupling", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
