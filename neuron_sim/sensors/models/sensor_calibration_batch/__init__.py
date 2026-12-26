"""Single-frame calibration of grouped three-axis sensors with explicit frame state."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_calibration_batch",
    summary="Runtime grouped calibration of three-axis sensors, with explicit frame state.",
    reference=("run",),
    kernel=("build", "BINDING", "emit", "execute_ops", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
