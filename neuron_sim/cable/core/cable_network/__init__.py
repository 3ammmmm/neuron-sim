"""Unilateral spring-damper branches sharing lumped cable nodes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_network",
    summary="Unilateral spring-damper cable branches with nodal loads and a semi-implicit node step.",
    reference=("CableNetwork", "run"),
    kernel=("build", "CableNetwork", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
