"""Tendon length and moment for a drum wound by a hinge, with optional idler cylinders."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tendon_spool",
    summary="Tendon length and moment for a drum wound by a hinge, with optional idler cylinders.",
    reference=("length_moment",),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
