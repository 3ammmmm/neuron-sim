"""Per-camera conservative AABB culling and stable, whole-record compaction."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_visibility",
    summary="Per-camera conservative bounding box culling with stable packing of visible instances.",
    reference=("RenderVisibility", "render_visibility"),
    kernel=("build", "RenderVisibility", "BINDING", "VisibilitySpec", "bind", "emit", "render_visibility"),
    static=(),
    host=(),
    device_entry="render_visibility",
    status="simulator",
    internal=False,
)
