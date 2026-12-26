"""Integrated thermal and species transfers at fixed-capacity SPH openings."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_open_enthalpy",
    summary="Apply SPH open boundaries and book enthalpy and species carried by departures and births.",
    reference=("sph_open_enthalpy",),
    kernel=("build", "BINDING", "Layout", "emit", "prepare", "unpack", "sph_open_enthalpy"),
    static=(),
    host=(),
    device_entry="sph_open_enthalpy",
    status="simulator",
    internal=False,
)
