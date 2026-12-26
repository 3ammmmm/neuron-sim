"""Subtree centres of mass, spatial inertias and motion axes in the tree's centre-of-mass frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="com_pos",
    summary="Subtree centres of mass, spatial inertias and motion axes of each kinematic tree.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("BINDING", "leaves", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
