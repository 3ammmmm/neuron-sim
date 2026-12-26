"""Discrete bending geometry of independent directed polylines."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_bending_geometry",
    summary="Edge lengths, tangents, bend angles and bend axes of directed cable polylines.",
    reference=("CableGeometry", "run"),
    kernel=("build", "CableGeometry", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
