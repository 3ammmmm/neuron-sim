"""One batched maximal-coordinate ball-joint velocity projection."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_ball_joint",
    summary="One batched maximal-coordinate ball-joint velocity projection.",
    reference=("BallJointResult", "run"),
    kernel=("build", "BINDING", "INPUTS", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
