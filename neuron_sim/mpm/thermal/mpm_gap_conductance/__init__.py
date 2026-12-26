"""Implicit heat exchange across prescribed signed-gap interfaces on material-resolved MPM grids."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_gap_conductance",
    summary="Implicit thermal resistance network across signed-gap interfaces of an MPM grid.",
    reference=("GapHeat", "run"),
    kernel=("build", "BINDING", "GapHeat", "GapData", "MASKS", "INDICES", "Model", "emit", "prepare", "unpack",
            "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
