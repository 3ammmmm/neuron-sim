"""Linear and angular acceleration of body-fixed points seen from moving reference axes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="relative_acceleration_view",
    summary="Compute the acceleration of a body-fixed point relative to a moving reference body.",
    reference=("RelativeAcceleration", "relative_acceleration_view"),
    kernel=("build", "BINDING", "RelativeAcceleration", "bind", "emit", "relative_acceleration_view"),
    static=(),
    host=(),
    device_entry="relative_acceleration_view",
    status="simulator",
    internal=False,
)
