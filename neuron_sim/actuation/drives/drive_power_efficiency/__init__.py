"""Directional mechanical efficiency of batched actuator transmissions."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_power_efficiency",
    summary="Directional drive and regeneration efficiency of batched actuator transmissions.",
    reference=("EfficiencyResult", "run"),
    kernel=("build", "BINDING", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
    build_arguments=(("nu", "actuator_moment.shape[1]"), ("nv", "actuator_moment.shape[2]")),
)
