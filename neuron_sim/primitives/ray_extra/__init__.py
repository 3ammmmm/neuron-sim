"""Ray intersections with cylinders and solid heightfields in the geometry frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="ray_extra",
    summary="Ray intersections with cylinders and solid heightfields in the geometry frame.",
    reference=("ray_cylinder", "ray_hfield"),
    kernel=("build", "MISS", "emit_ray_cylinder_hit", "Terrain", "emit_ray_hfield_hit", "emit_ray_cylinder",
            "emit_ray_hfield", "execute_ops"),
    static=("CELL_CORNERS",),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
