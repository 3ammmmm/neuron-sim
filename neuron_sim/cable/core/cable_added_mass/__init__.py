"""Lumped transverse added mass for piecewise straight cables, with independent node solves."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_added_mass",
    summary="Transverse fluid added mass on cable nodes and the resulting node acceleration and step.",
    reference=("CableAddedMass", "run"),
    kernel=("build", "CableAddedMass", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
