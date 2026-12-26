"""Elastic bending of directed cable chains, indexed by hinge node."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_bending",
    summary="Elastic bending energies, hinge forces and node loads on directed cable chains.",
    reference=("BEND_DIRECTION_FLOOR", "CableBending", "run"),
    kernel=("build", "BEND_DIRECTION_FLOOR", "CableBending", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
