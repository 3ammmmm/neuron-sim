"""Boussinesq thermal buoyancy for SPH particles relative to each material's hydrostatic state."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_thermal_buoyancy",
    summary="Boussinesq thermal buoyancy with a semi-implicit Euler update of SPH particles.",
    reference=("sph_thermal_buoyancy",),
    kernel=("build", "BINDING", "emit", "execute_ops", "prepare", "sph_thermal_buoyancy"),
    static=(),
    host=(),
    device_entry="sph_thermal_buoyancy",
    status="simulator",
    internal=False,
)
