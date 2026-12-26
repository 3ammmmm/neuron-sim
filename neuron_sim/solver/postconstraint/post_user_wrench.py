"""User-applied part of the postconstraint external body wrench."""

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math

OPERATOR = Operator(
    name="post_user_wrench",
    summary="External body wrench from user-applied forces, with the moment taken about the subtree centre of mass of the body's root.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, model, xfrc_applied, xipos, subtree_com):
    """Borrow resident body fields; return an owned (nbody, 6) torque:force tile."""
    result = cx.temp(model.nbody, 6)
    world = result.rows(0, 1)
    cx.issue("fill", world, world, 0.)
    count = model.nbody - 1
    if count:
        bodies = result.rows(1, count)
        applied = xfrc_applied.rows(1, count)
        force = applied.cols(0, 3)
        arm = _conv.gather_static(cx, subtree_com, model.body_rootid[1:])
        cx.issue("sub", arm, xipos.rows(1, count), arm)
        moment = _math.emit_cross(cx, arm, force)
        cx.release(arm)
        cx.issue("add", bodies.cols(0, 3), applied.cols(3, 3), moment)
        cx.release(moment)
        cx.issue("copy", bodies.cols(3, 3), force)
    return result
