"""Per-environment trajectory playback clocks with implicit PD."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_trajectory_clock",
    summary="Playback clock with pause, reset and slew, Hermite target sampling and a coupled implicit PD step.",
    reference=("ClockState", "StepResult", "step"),
    kernel=("build", "BINDING", "ClockSpec", "ClockState", "StepResult", "bind", "emit", "unpack", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
