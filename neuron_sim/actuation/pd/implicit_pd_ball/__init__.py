"""Implicit ball-joint feedback in the current joint's tangent frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="implicit_pd_ball",
    summary="Ball-joint implicit feedback and post-limit acceleration in the joint's tangent frame.",
    reference=("step",),
    kernel=("build", "BINDING", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="chip",
    internal=False,
)
