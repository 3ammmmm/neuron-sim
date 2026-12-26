"""Subtree momentum, with velocities expressed at the respective centers of mass."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="subtree_vel",
    summary="Subtree linear velocity and angular momentum about each subtree centre of mass.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("BINDING", "MIN_MASS", "coefficients"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
