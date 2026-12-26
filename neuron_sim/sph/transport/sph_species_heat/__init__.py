"""Conservative SPH species diffusion with enthalpy mixing and conduction on the same slots."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_species_heat",
    summary="SPH species diffusion followed by enthalpy mixing and heat conduction on the same slots.",
    reference=("sph_species_heat",),
    kernel=("build", "emit", "sph_species_heat"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="sph_species_heat",
    status="simulator",
    internal=False,
)
