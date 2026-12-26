"""Position, orientation and velocity of one body observed from a moving reference frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="relative_observation",
    summary="Observe one body per environment in the axes of a moving reference body or the world.",
    reference=("RelativeObservation", "relative_observation"),
    kernel=("build", "BINDING", "RelativeObservation", "bind", "emit", "unpack", "relative_observation"),
    static=(),
    host=(),
    device_entry="relative_observation",
    status="simulator",
    internal=False,
)
