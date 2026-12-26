"""Material-resolved MPM enthalpy update for simultaneous boundary requests."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_combined_heat_boundary",
    summary="Material-resolved MPM enthalpy update for simultaneous boundary requests.",
    reference=("CombinedHeatBoundary", "run"),
    kernel=("build", "BINDING", "CombinedHeatBoundary", "Spec", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
