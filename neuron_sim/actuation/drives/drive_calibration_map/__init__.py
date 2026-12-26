"""Signed drive torque and loss from rectangular calibration maps."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_calibration_map",
    summary="Signed drive torque and loss looked up in rectangular calibration maps, one map per actuator.",
    reference=("CalibrationResult", "run"),
    kernel=("build", "BINDING", "MapSpec", "CalibrationResult", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
