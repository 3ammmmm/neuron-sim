"""Asynchronous pose measurements fused into a batched pose prior and covariance."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pose_measurement_update",
    summary="Fuse asynchronous position and rotation measurements into a pose prior with one linearized update.",
    reference=("PoseUpdate", "pose_measurement_update"),
    kernel=("build", "BINDING", "PoseData", "PoseUpdate", "Layout", "emit", "prepare", "pose_measurement_update"),
    static=(),
    host=(),
    device_entry="pose_measurement_update",
    status="simulator",
    internal=False,
)
