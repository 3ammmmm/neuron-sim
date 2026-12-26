"""Sequential velocity projection at fixed, already projected PBD positions."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_velocity_tangent",
    summary="Ordered velocity projection of prescribed or one-sided edge length rates at fixed PBD positions.",
    reference=("VelocityTangent", "pbd_velocity_tangent"),
    kernel=("build", "BINDING", "VelocityTangent", "emit", "prepare", "pbd_velocity_tangent"),
    static=(),
    host=(),
    device_entry="pbd_velocity_tangent",
    status="simulator",
    internal=False,
)
