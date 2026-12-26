"""Irreversible, tension-driven creep of directed cable segments with runtime history."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_axial_creep",
    summary="Tension-driven permanent extension, tension and node loads of directed cable segments.",
    reference=("CableAxialCreep", "run"),
    kernel=("build", "CableAxialCreep", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
