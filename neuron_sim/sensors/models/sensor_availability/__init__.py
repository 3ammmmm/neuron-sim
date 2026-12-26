"""Batched sensor outages and priority routing with replayable random draws."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_availability",
    summary="Batched sensor outages and priority routing with replayable random draws.",
    reference=("AVAILABLE", "FAILED", "RECOVERING", "AvailabilityState", "AvailabilityResult", "sensor_availability"),
    kernel=("build", "BINDING", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
