"""Temperature-shifted parallel Maxwell branches on a shared MPM grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_thermo_relaxation",
    summary="Temperature-shifted parallel Maxwell branches on a shared MPM grid.",
    reference=("ThermoRelaxation", "run"),
    kernel=("build", "ThermoRelaxation", "TABLES", "BINDING", "ParticleData", "Grid", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
