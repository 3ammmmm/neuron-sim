"""Signed relative body motion projected onto axes attached to reference bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_moving_axes",
    summary="Project observed minus reference body motion onto runtime-selected reference axes.",
    reference=("MovingAxes", "view_moving_axes"),
    kernel=("build", "BINDING", "MovingAxes", "emit", "view_moving_axes"),
    static=(),
    host=(),
    device_entry="view_moving_axes",
    status="simulator",
    internal=False,
)
