"""Fixed-round joint impulses on shared rigid-body velocities."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_joint_rows",
    summary="Fixed-order projected Gauss-Seidel joint rows on shared rigid-body velocities.",
    reference=("JointRows", "pgs_joint_rows"),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
