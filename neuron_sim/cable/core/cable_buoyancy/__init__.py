"""Hydrostatic buoyancy on piecewise straight cable centerlines."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_buoyancy",
    summary="Hydrostatic buoyancy integrated along the submerged length of cable edges.",
    reference=("CableBuoyancy", "run"),
    kernel=("build", "CableBuoyancy", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
