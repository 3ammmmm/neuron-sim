"""Ray intersections with planes, spheres, capsules, ellipsoids and boxes in the geometry frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="ray_prim",
    summary="Ray intersections with planes, spheres, capsules, ellipsoids and boxes in the geometry frame.",
    reference=("ray_plane", "ray_sphere", "ray_capsule", "ray_ellipsoid", "ray_box"),
    kernel=("build", "BINDING", "emit_ray_plane_hit", "emit_ray_sphere_hit", "emit_ray_ellipsoid_hit",
            "emit_ray_capsule_hit", "emit_ray_box_hit", "emit_ray_plane", "emit_ray_sphere", "emit_ray_capsule",
            "emit_ray_ellipsoid", "emit_ray_box"),
    static=("MINVAL", "BOX_AXIS", "BOX_IFACE", "BOX_SIDE"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
