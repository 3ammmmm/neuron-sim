"""Implicit spring-damper TGS normals for shared maximal-coordinate bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_compliance",
    summary="Implicit spring-damper TGS normal solves over shared rigid bodies.",
    reference=("ComplianceTrace", "tgs_compliance"),
    kernel=("build", "ComplianceTrace", "BINDING", "emit", "tgs_compliance"),
    static=(),
    host=(),
    device_entry="tgs_compliance",
    status="simulator",
    internal=False,
)
