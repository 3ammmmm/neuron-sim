"""Local SPH pressure for supplied particle densities."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_pressure",
    summary="Linear SPH equation of state: pressure from supplied particle densities.",
    reference=("sph_pressure",),
    kernel=("build", "BINDING", "emit", "sph_pressure"),
    static=(),
    host=(),
    device_entry="sph_pressure",
    status="simulator",
    internal=False,
)
