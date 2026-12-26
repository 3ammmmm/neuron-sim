# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_util_spatial.c (MuJoCo 4.1.0).
# Changes: batched normal-only makeFrame; resident per-contact tile operations.
"""Complete a right-handed ellipsoid contact frame on resident tiles."""

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt

OPERATOR = Operator(
    name="ellipsoid_pair_contact_frame",
    summary="Right-handed contact frames completed from ellipsoid pair normals.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _normalize_into(cx, vector, output):
    squared = emit_dot3(cx, vector, vector)
    inverse = emit_rsqrt(cx, squared, steps=1)
    cx.release(squared)
    for col in range(3):
        cx.issue('mul', output.cols(col), vector.cols(col), inverse)
    cx.release(inverse)


def emit(cx, normal):
    """Borrow geom1-to-geom2 normals (length >= 0.5); return owned row-major frames."""
    rows, width = normal.shape
    if width != 3:
        raise ValueError('expected three normal components')
    frame = cx.temp(rows, 9)
    axis, tangent = frame.cols(0, 3), frame.cols(3, 3)
    _normalize_into(cx, normal, axis)
    magnitude = cx.binary('abs', axis.cols(1))
    seed = cx.temp(rows, 3)
    cx.issue('fill', seed.cols(0), seed.cols(0), 0.)
    cx.issue('lt', seed.cols(1), magnitude, .5)
    cx.issue('ge', seed.cols(2), magnitude, .5)
    cx.release(magnitude)
    perpendicular = emit_cross(cx, axis, seed)
    cx.release(seed)
    projected = emit_cross(cx, perpendicular, axis)
    cx.release(perpendicular)
    _normalize_into(cx, projected, tangent)
    cx.release(projected)
    bitangent = emit_cross(cx, axis, tangent)
    cx.issue('copy', frame.cols(6, 3), bitangent)
    cx.release(bitangent)
    return frame
