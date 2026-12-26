"""Timestamped actuator controls with a fractional delay and selectable drive response."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_fractional_delay",
    summary="Records timestamped controls in a ring, samples them after a delay and drives first- or second-order actuators.",
    reference=("History", "DriveResult", "run"),
    kernel=("build", "BINDING", "emit", "bind"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
    build_arguments=(("nu", "ctrl.shape[1]"), ("nv", "actuator_moment.shape[2]"),
                     ("capacity", "history_time.shape[1]")),
)
