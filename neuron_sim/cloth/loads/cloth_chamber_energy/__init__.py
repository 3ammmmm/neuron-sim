"""Two-frame chamber work, simultaneous transport and two-sided cloth loads."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_chamber_energy",
    summary="Adiabatic volume work, heat and simultaneous gas transport between closed cloth chambers.",
    reference=("ClothChamberEnergy", "cloth_chamber_energy"),
    kernel=("build", "ClothChamberEnergy", "Mesh", "bind", "emit", "cloth_chamber_energy"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="cloth_chamber_energy",
    status="simulator",
    internal=False,
)
