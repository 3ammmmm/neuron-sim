"""Objective viscous twist and local heating of directed cable chains."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_twist_dissipation",
    summary="Viscous hinge twist torques, exact spin impulses and local heating on open cable chains.",
    reference=("CableTwistDissipation", "run"),
    kernel=("build", "CableTwistDissipation", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
