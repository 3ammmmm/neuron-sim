"""Axial spring forces on individual directed cable edges."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_axial_force",
    summary="Axial spring forces and extensions on directed cable edges.",
    reference=("AxialForce", "run"),
    kernel=("build", "AxialForce", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
