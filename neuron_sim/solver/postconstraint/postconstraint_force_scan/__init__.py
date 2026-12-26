"""Backward force pass of mj_rnePostConstraint."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="postconstraint_force_scan",
    summary="Sum net body wrenches from the leaves to the roots into the internal wrench of each body.",
    reference=("postconstraint_force_scan",),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
