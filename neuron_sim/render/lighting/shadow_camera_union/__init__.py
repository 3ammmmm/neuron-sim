"""Shared directional shadow projections fitted to the union of batched camera frusta."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="shadow_camera_union",
    summary="Shared directional shadow projections fitted to the union of batched camera frusta.",
    reference=("ShadowCameraUnion", "run"),
    kernel=("build", "BINDING", "ShadowCameraUnion", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
