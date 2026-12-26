"""Explicit ideal-gas energy balance on moving closed FEM walls."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_chamber_heat",
    summary="Explicit ideal-gas energy balance on moving closed FEM walls.",
    reference=("FemChamberHeat", "fem_chamber_heat"),
    kernel=("build", "FemChamberHeat", "emit", "ChamberKernel", "run", "fem_chamber_heat"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="fem_chamber_heat",
    status="simulator",
    internal=False,
)
