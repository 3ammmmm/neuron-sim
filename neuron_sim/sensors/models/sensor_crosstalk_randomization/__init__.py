"""Single-frame sensor crosstalk with per-environment group gains."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_crosstalk_randomization",
    summary="Mix sensor channels simultaneously through randomized per-environment group gains, then clip.",
    reference=("sensor_crosstalk_randomization",),
    kernel=("build", "BINDING", "bind", "sensor_crosstalk_randomization", "emit"),
    static=(),
    host=(),
    device_entry="sensor_crosstalk_randomization",
    status="simulator",
    internal=False,
)
