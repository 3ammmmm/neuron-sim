"""Contact-free postconstraint external body wrenches, in root-COM frames."""

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.postconstraint import post_user_wrench as _post_user_wrench, postconstraint_equality_force as _postconstraint_equality_force

OPERATOR = Operator(
    name="post_weld_user_torque",
    summary="Contact-free external body wrenches from equality forces and user-applied loads.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, model, efc_force, xpos, xquat, subtree_com, xfrc_applied, xipos):
    """Borrow resident inputs and return an owned (nbody, 6) world-axis torque:force tile."""
    result = _postconstraint_equality_force.emit(cx, model, efc_force, xpos, xquat, subtree_com)
    applied = _post_user_wrench.emit(cx, model, xfrc_applied, xipos, subtree_com)
    cx.issue("add", result, result, applied)
    cx.release(applied)
    return result
