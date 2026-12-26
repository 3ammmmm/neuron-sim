"""Explicit MPM heat exchange on the six exterior faces of a finite grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_thermal_boundary",
    summary="Explicit MPM heat exchange on the six exterior faces of a finite grid.",
    reference=("ThermalBoundary", "run"),
    kernel=("build", "BINDING", "ThermalBoundary", "ThermalData", "Grid", "emit", "execute_ops", "frame", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
