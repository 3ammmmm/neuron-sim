"""Convex face clipping and four-point contact manifolds for one pair of faces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="convex",
    summary="Convex face clipping and four-point contact manifolds for one pair of faces.",
    reference=("manifold_points", "closest_segment_point_plane", "project_pt_onto_plane",
               "project_poly_onto_plane", "project_poly_onto_poly_plane", "point_in_front_of_plane",
               "clip_edge_to_planes", "clip", "create_contact_manifold"),
    kernel=("build", "BINDING", "execute_ops", "emit_manifold_points", "emit_clip_edge_to_planes", "emit_clip",
            "emit_create_contact_manifold", "slot_bound"),
    static=("PREVIOUS_OR_SELF",),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
