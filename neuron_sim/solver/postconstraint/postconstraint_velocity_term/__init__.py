"""Velocity product of each body's own dofs in the forward pass of mj_rnePostConstraint."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="postconstraint_velocity_term",
    summary="Each body's own sum of cdof_dot times qvel, without parent acceleration or cdof times qacc.",
    reference=("postconstraint_velocity_term",),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
