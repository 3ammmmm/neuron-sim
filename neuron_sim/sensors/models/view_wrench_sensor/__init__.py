"""Batched force and torque readings at body-fixed sensor mounts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_wrench_sensor",
    summary="Batched six-channel force and torque readings at body-fixed sensor mounts with calibration and saturation.",
    reference=("WrenchSensorResult", "view_wrench_sensor"),
    kernel=("build", "BINDING", "WrenchData", "prepare", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
