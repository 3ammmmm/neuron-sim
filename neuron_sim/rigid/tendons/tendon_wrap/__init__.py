"""Arc length and contact points of a tendon wrapping one sphere or cylinder."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tendon_wrap",
    summary="Arc length and contact points of a tendon wrapping one sphere or cylinder.",
    reference=("wrap_circle", "wrap_inside", "wrap"),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
