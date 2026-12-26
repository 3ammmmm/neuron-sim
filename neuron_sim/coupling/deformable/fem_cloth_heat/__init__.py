"""Heat exchange between FEM and cloth surfaces at statically paired material samples."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_cloth_heat",
    summary="Heat exchange between FEM and cloth surfaces at paired material samples.",
    reference=("HeatSide", "FixedHeatSide", "FemClothHeat", "fem_cloth_heat"),
    kernel=("build", "HeatSide", "FixedHeatSide", "FemClothHeat", "LEGACY_BINDING", "emit", "prepare",
            "fem_cloth_heat"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="fem_cloth_heat",
    status="simulator",
    internal=False,
)
