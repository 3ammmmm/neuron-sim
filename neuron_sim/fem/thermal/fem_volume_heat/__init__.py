"""Tetrahedral conduction, surface exchange and prescribed volume heat loads."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_volume_heat",
    summary="Volumetric heat sources, Fourier conduction and surface exchange advancing nodal temperature.",
    reference=("FemVolumeConduction", "fem_volume_conduction", "FemVolumeHeat", "fem_volume_heat"),
    kernel=("build", "SOURCE_BINDING", "FemVolumeHeat", "FemVolumeConduction", "emit", "HeatKernel",
            "fem_volume_heat", "emit_conduction", "ConductionKernel", "build_conduction", "fem_volume_conduction"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="fem_volume_heat",
    status="simulator",
    internal=False,
    entries=(("fem_volume_conduction", "fem_volume_conduction",
              "Integrate material Fourier flux on reference tets and convection on current faces."),),
)
