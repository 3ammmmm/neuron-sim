"""Sweep one convex shape through the scene and report the first hit and the initial overlaps."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="shape_query",
    summary="Sweep one convex shape through the scene and report the first hit and the initial overlaps.",
    reference=("run",),
    kernel=("build", "emit", "build_resident"),
    static=("BINDING", "ITERATIONS", "STAGES", "Core", "Query", "ShapeQuery", "extension", "resolve", "prepare"),
    host=("Batch", "batch", "shape_query"),
    device_entry=None,
    status="chip",
    internal=False,
)
