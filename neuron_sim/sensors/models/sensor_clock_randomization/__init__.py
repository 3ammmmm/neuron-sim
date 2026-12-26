"""Batched sensor clocks with piecewise constant oscillator and sample rates."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_clock_randomization",
    summary="Batched sensor clocks with randomized offsets and rates, counting sample ticks per frame.",
    reference=("SensorClockState", "SensorClockResult", "sensor_clock_randomization"),
    kernel=("build", "BINDING", "SensorClockState", "SensorClockResult", "emit", "sensor_clock_randomization"),
    static=(),
    host=(),
    device_entry="sensor_clock_randomization",
    status="simulator",
    internal=False,
)
