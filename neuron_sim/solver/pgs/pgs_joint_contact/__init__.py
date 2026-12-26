"""Fixed-round PGS on the standalone joint/contact array ports."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_joint_contact",
    summary="Fixed-round projected Gauss-Seidel over equalities, unilateral limits and friction contacts.",
    reference=("Family", "JointContact", "pgs_joint_contact"),
    kernel=("build", "BINDING", "Family", "JointContact", "execute_ops", "emit", "pgs_joint_contact"),
    static=(),
    host=(),
    device_entry="pgs_joint_contact",
    status="simulator",
    internal=False,
)
