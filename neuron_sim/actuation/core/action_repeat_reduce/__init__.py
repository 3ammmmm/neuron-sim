"""Bounded action repeats reduced on independent environment lanes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="action_repeat_reduce",
    summary="Bounded action repeats with discounted reward on independent environment lanes.",
    reference=("ActionRepeatResult", "action_repeat_reduce"),
    kernel=("build", "ActionRepeatResult", "BINDING", "bind", "emit", "action_repeat_reduce"),
    static=(),
    host=(),
    device_entry="action_repeat_reduce",
    status="simulator",
    internal=False,
)
