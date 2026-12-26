"""Resident thermal bending and nodal couples for directed chains."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_thermal_bend",
    summary="Resident thermal bending and nodal couples for directed chains.",
    reference=("CableThermalBend", "run"),
    kernel=("build", "CableThermalBend", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
