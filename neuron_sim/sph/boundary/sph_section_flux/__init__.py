"""Integrated SPH transfers through a translating section."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_section_flux",
    summary="Integrate SPH mass, momentum, enthalpy and species crossing a translating planar section.",
    reference=("sph_section_flux",),
    kernel=("build", "BINDING", "emit", "execute_ops", "sph_section_flux"),
    static=(),
    host=(),
    device_entry="sph_section_flux",
    status="simulator",
    internal=False,
)
