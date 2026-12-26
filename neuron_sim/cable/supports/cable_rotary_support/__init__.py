"""Runtime cable rotary supports with static slot-to-node connectivity."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_rotary_support",
    summary="Runtime cable rotary supports with static slot-to-node connectivity.",
    reference=("CableRotarySupport", "run"),
    kernel=("build", "CableRotarySupport", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
