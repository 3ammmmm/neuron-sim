"""Fixed-count TGS velocity drives on linear generalized coordinates."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_joint_motor_budget",
    summary="Fixed-count TGS velocity drives with a signed whole-step force budget and joint stops.",
    reference=("JointMotorStep", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
