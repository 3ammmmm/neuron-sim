"""Implicit spring-damper joint rows on shared rigid-body velocities."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_compliant_joint",
    summary="Fixed-sweep implicit spring-damper joint rows on shared rigid-body velocities.",
    reference=("CompliantJoint", "pgs_compliant_joint"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
