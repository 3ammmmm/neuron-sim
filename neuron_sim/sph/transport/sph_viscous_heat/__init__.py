"""Physical SPH viscosity work converted into particle internal energy."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_viscous_heat",
    summary="Recover physical SPH viscous pair work and commit it as particle heat and temperature.",
    reference=("sph_viscous_heat",),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
