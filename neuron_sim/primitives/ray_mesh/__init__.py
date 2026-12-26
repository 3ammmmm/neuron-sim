"""Nearest ray intersection with the raw triangles of a mesh, in mesh coordinates."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="ray_mesh",
    summary="Nearest ray intersection with the raw triangles of a mesh, in mesh coordinates.",
    reference=("ray_triangle", "ray_mesh"),
    kernel=("build", "BINDING", "RAY_MISS_T", "BLOCK", "emit_ray_mesh_hit", "emit_ray_mesh", "execute_ops"),
    static=("mesh_coef",),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
