"""Particle calorimetry with tabulated, piecewise-linear specific heat per material."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_heat_capacity_curve",
    summary="Particle calorimetry that applies heat through piecewise-linear specific heat curves.",
    reference=("HeatCapacityCurve", "run"),
    kernel=("build", "HeatCapacityCurve", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
