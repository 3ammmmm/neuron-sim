"""Unilateral XPBD limits on the angle between two directed particle pairs."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_vector_angle_limits",
    summary="Lower and upper limits on the angle between two directed particle pairs, projected in Jacobi rounds.",
    reference=("VectorAngleLimits", "pbd_vector_angle_limits"),
    kernel=("build", "VectorAngleLimits", "BINDING", "emit", "pbd_vector_angle_limits"),
    static=(),
    host=(),
    device_entry="pbd_vector_angle_limits",
    status="simulator",
    internal=False,
)
