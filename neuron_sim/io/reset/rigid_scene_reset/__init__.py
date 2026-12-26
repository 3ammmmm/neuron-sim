"""Rigid scene reset that moves the free roots of selected environments and bodies by one rigid transform."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="rigid_scene_reset",
    summary="Apply one rigid transform and added velocity to the free roots of selected environments.",
    reference=("rigid_scene_reset",),
    kernel=("build", "BINDING", "bind", "emit", "unpack", "rigid_scene_reset"),
    static=(),
    host=(),
    device_entry="rigid_scene_reset",
    status="simulator",
    internal=False,
)
