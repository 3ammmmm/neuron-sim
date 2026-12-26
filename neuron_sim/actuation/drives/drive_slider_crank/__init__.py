"""Independent offset slider-crank drives with stroke stops and force limits."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_slider_crank",
    summary="Planar offset slider-crank drive kinematics, stroke stops and transmitted force.",
    reference=("SliderCrankResult", "run"),
    kernel=("build", "SliderCrankResult", "BINDING", "DriveSpec", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
