# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched query poses.
"""Prepare the four independent legacy multiCCD query poses in caller SBUF."""

from math import cos, sin

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_mat_mat, emit_mat_t, emit_mat_vec, emit_quat_to_mat
from neuron_sim.primitives.prim_rsqrt import emit_normalize3

OPERATOR = Operator(
    name="capsule_cylinder_perturb_pose",
    summary="Four perturbed capsule and cylinder query poses for legacy multiCCD.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _queries(cx, tile):
    result = cx.temp(4, tile.shape[1])
    for query in range(4):
        cx.issue('copy', result.rows(query, 1), tile)
    return result


def _rotate(cx, pos, mat, origin, rotation):
    relative = cx.binary('sub', origin, pos)
    offsets = _queries(cx, relative)
    cx.release(relative)
    delta = emit_mat_vec(cx, rotation, offsets)
    cx.issue('sub', delta, delta, offsets)
    cx.release(offsets)
    positions = _queries(cx, pos)
    cx.issue('sub', positions, positions, delta)
    cx.release(delta)
    matrices = _queries(cx, mat)
    rotated = emit_mat_mat(cx, rotation, matrices)
    cx.release(matrices)
    return positions, rotated


def emit(cx, cap_pos, cap_mat, cyl_pos, cyl_mat, contact_pos, contact_normal):
    """Borrow [P,G,1,3 or 9] poses/contact, return cap pos/mat then cyl pos/mat.

    Returned tiles own four query rows: tangent 1 (-,+), tangent 2 (-,+).
    Matrices are row-major; the input normal points from capsule to cylinder.
    """
    normal, length = emit_normalize3(cx, contact_normal)
    cx.release(length)
    magnitude = cx.binary('abs', normal.cols(1))
    use_y = cx.binary('lt', magnitude, .5)
    cx.release(magnitude)
    seed = cx.temp(1, 3)
    cx.issue('fill', seed.cols(0), seed.cols(0), 0.)
    cx.issue('copy', seed.cols(1), use_y)
    cx.issue('recip_step', seed.cols(2), use_y, 1.)
    cx.release(use_y)
    perpendicular = emit_cross(cx, normal, seed)
    cx.release(seed)
    projected = emit_cross(cx, perpendicular, normal)
    cx.release(perpendicular)
    first, length = emit_normalize3(cx, projected)
    cx.release(projected)
    cx.release(length)
    second = emit_cross(cx, normal, first)
    cx.release(normal)
    quat = cx.temp(4, 4)
    cx.issue('fill', quat.cols(0), quat.cols(0), cos(.0005))
    for index, axis in enumerate((first, second)):
        for sign_index, sign in enumerate((-1, 1)):
            cx.issue('scale', quat.rows(2 * index + sign_index, 1).cols(1, 3), axis, sign * sin(.0005))
        cx.release(axis)
    rotation = emit_quat_to_mat(cx, quat)
    cx.release(quat)
    capsule = _rotate(cx, cap_pos, cap_mat, contact_pos, rotation)
    inverse = emit_mat_t(cx, rotation)
    cx.release(rotation)
    cylinder = _rotate(cx, cyl_pos, cyl_mat, contact_pos, inverse)
    cx.release(inverse)
    return *capsule, *cylinder
