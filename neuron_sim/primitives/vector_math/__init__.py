"""Vector, quaternion and spatial-algebra helpers shared by the engine."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="vector_math",
    summary="Vector, quaternion and spatial-algebra helpers as NumPy functions and as tile emitters.",
    reference=("safe_div", "matmul_unroll", "norm", "normalize_with_norm", "normalize", "rotate", "quat_inv",
               "quat_sub", "quat_mul", "quat_mul_axis", "quat_to_mat", "quat_to_axis_angle",
               "axis_angle_to_quat", "quat_integrate", "deriv_expmap", "inert_mul", "sign", "transform_motion",
               "motion_cross", "motion_cross_force", "orthogonals", "make_frame", "closest_segment_point",
               "closest_segment_point_and_dist", "closest_segment_to_segment_points"),
    kernel=("emit_dot3", "emit_cross", "emit_scale_add", "emit_mat_vec", "emit_mat_t_vec", "emit_mat_mat",
            "emit_mat_t", "emit_quat_inv", "emit_quat_mul_axis", "emit_quat_mul", "emit_rotate",
            "emit_quat_to_mat", "emit_quat_sub", "emit_axis_angle_to_quat", "emit_quat_integrate",
            "emit_motion_cross", "emit_motion_cross_force", "emit_transform_motion", "emit_inert_mul",
            "emit_mul_m", "emit_site_jac", "emit_apply_ft", "emit_factor6", "emit_solve6"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
    pattern="emitter",
)
