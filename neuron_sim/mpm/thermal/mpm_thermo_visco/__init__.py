"""Directional thermal reference followed by a temperature-shifted Maxwell step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_thermo_visco",
    summary="Directional thermal split followed by a temperature-shifted Maxwell history step.",
    reference=("ThermoVisco", "run"),
    kernel=("build", "ThermoVisco", "ParticleData", "Grid", "emit", "prepare", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
