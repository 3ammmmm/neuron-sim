"""Tendon length and moment over a site-bounded chain of independently moving cylinders."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tendon_chain",
    summary="Tendon length and moment over a site-bounded chain of independently moving cylinders.",
    reference=("length_moment",),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
