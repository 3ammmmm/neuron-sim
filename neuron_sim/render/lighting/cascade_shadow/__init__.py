"""Directional shadow cascades fitted to batched perspective cameras and filtered against per-cascade depth maps."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cascade_shadow",
    summary="Directional shadow cascades fitted to batched perspective cameras and filtered against per-cascade depth maps.",
    reference=("CascadeProjection", "CascadeShadow", "cascade_projection", "cascade_shadow"),
    kernel=("build", "BINDING", "CascadeProjection", "CascadeShadow", "CascadeSpec", "bind", "unpack", "emit",
            "cascade_shadow"),
    static=(),
    host=(),
    device_entry="cascade_shadow",
    status="simulator",
    internal=False,
)
