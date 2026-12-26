"""Batched XPBD tracking of moving kinematic frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_goal_motion",
    summary="XPBD tracking of particle offsets attached to moving kinematic frames, with frame reactions.",
    reference=("GoalMotion", "pbd_goal_motion"),
    kernel=("build", "GoalMotion", "Model", "BINDING", "emit", "prepare", "pbd_goal_motion"),
    static=(),
    host=(),
    device_entry="pbd_goal_motion",
    status="simulator",
    internal=False,
)
