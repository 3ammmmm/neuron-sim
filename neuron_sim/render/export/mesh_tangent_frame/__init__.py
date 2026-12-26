"""Per-corner tangent frames with static connectivity and live mesh attributes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mesh_tangent_frame",
    summary="Per-corner tangent frames with static connectivity and live mesh attributes.",
    reference=("MeshTangentFrame", "mesh_tangent_frame"),
    kernel=("build", "MeshTangentFrame", "BINDING", "emit", "mesh_tangent_frame"),
    static=(),
    host=(),
    device_entry="mesh_tangent_frame",
    status="simulator",
    internal=False,
)
