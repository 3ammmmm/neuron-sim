"""Uniformly spaced digitization of sensor channels with hysteresis."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_digitizer",
    summary="Runtime float32 digitization of independent sensor channels with hysteresis.",
    reference=("DigitizerResult", "sensor_digitizer"),
    kernel=("build", "BINDING", "DigitizerResult", "emit", "run", "sensor_digitizer"),
    static=(),
    host=(),
    device_entry="sensor_digitizer",
    status="simulator",
    internal=False,
)
