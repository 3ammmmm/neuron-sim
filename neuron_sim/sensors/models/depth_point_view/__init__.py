"""Depth images unprojected to points in a rigid reference frame and packed per camera."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="depth_point_view",
    summary="Unproject perspective depth images into reference-frame points packed per camera up to a capacity.",
    reference=("DepthPointView", "depth_point_view"),
    kernel=("build", "BINDING", "DepthPointView", "Scene", "bind", "emit", "depth_point_view"),
    static=(),
    host=(),
    device_entry="depth_point_view",
    status="simulator",
    internal=False,
)
