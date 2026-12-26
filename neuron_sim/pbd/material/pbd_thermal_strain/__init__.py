"""Reversible thermal offsets for sequential XPBD distance constraints."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_thermal_strain",
    summary="Sequential XPBD distance projection toward rest lengths shifted by thermal expansion.",
    reference=("ThermalStep", "pbd_thermal_strain"),
    kernel=("build", "ThermalStep", "Model", "BINDING", "emit", "prepare", "pbd_thermal_strain"),
    static=(),
    host=(),
    device_entry="pbd_thermal_strain",
    status="simulator",
    internal=False,
)
