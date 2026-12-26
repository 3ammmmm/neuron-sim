"""Implicit grey-body radiation on an MPM grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_radiative_boundary",
    summary="Implicit grey-body radiation exchange with conservative MPM grid enthalpy transfer.",
    reference=("RadiativeBoundary", "run"),
    kernel=("build", "BINDING", "RadiativeBoundary", "BoundaryData", "MAX_FLOAT", "Model", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
