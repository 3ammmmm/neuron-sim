"""Shared path-tracing formulas (frames, direction sampling, GGX, Fresnel, MIS, normal maps) in NumPy and as kernel
emitters."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pathtrace_math",
    summary="Shared path-tracing formulas (frames, sampling, GGX, Fresnel, MIS, normal maps) in NumPy and as kernel "
            "emitters.",
    reference=("luminance", "dot", "normalize", "cross", "reflect", "orthonormal_basis", "to_world", "to_local",
               "sincos_turn", "cosine_hemisphere", "uniform_cone", "ggx_d", "ggx_lambda", "ggx_g1", "ggx_g2",
               "ggx_sample_visible", "schlick", "fresnel_dielectric", "refract", "power_heuristic", "offset_origin",
               "tangent_frame", "perturb_normal"),
    kernel=("PathWork", "execute_ops", "emit_luminance", "emit_dot", "emit_normalize", "emit_cross", "emit_reflect",
            "emit_basis", "emit_to_world", "emit_to_local", "emit_sincos_turn", "emit_cosine_hemisphere",
            "emit_uniform_cone", "emit_ggx_d", "emit_ggx_lambda", "emit_ggx_g1", "emit_ggx_g2",
            "emit_ggx_sample_visible", "emit_schlick", "emit_fresnel_dielectric", "emit_refract",
            "emit_power_heuristic", "emit_offset_origin", "emit_tangent_frame", "emit_perturb_normal"),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)
