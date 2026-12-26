"""Axial damping on individual directed cable edges."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_axial_damping",
    summary="Axial damping forces and signed length rates on directed cable edges.",
    reference=("AxialDamping", "run"),
    kernel=("build", "AxialDamping", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
