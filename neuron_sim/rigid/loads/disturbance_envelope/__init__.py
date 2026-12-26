"""Step-averaged disturbances at linearly moving body-local points."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="disturbance_envelope",
    summary="Step-averaged disturbance schedules at moving body-local points with user-load feedback.",
    reference=("disturbance_envelope",),
    kernel=("build", "DisturbanceHistory", "BINDING", "Frame", "emit", "frame", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
