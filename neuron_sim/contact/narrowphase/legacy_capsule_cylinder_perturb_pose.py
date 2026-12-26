# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched query poses.
"""Pose preparation for legacy multiCCD, independent of penetration queries."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math import reference as _math

OPERATOR = Operator(
    name="legacy_capsule_cylinder_perturb_pose",
    summary="Perturbed capsule and cylinder poses for the four legacy multiCCD queries.",
    reference=("legacy_capsule_cylinder_perturb_pose",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def _rotate_frame(pos, mat, origin, rot):
    rel = (origin - pos)[:, None, :, None]
    displacement = ((rot @ rel) - rel)[..., 0]
    return pos[:, None, :] - displacement, rot @ mat[:, None, :, :]


def legacy_capsule_cylinder_perturb_pose(cap_pos, cap_mat, cyl_pos, cyl_mat, contact_pos, contact_normal):
    """Return (cap_pos, cap_mat, cyl_pos, cyl_mat) for four queries per environment.

    Supply world positions/normals (N,3) and orientation matrices (N,3,3).
    Axis 1 of each output orders the two tangents, negative then positive angle each.
    The primary contact must have a valid capsule-to-cylinder normal.
    """
    normal = contact_normal * (1 / _math.norm(contact_normal))[..., None]
    seed = np.eye(3, dtype=normal.dtype)[np.where(abs(normal[:, 1]) < .5, 1, 2)]
    tangent = _math.normalize(np.cross(np.cross(normal, seed), normal))
    axes = np.stack((tangent, np.cross(normal, tangent)), axis=1)
    angles = np.asarray([-.001, .001], dtype=normal.dtype)
    quat = _math.axis_angle_to_quat(axes[:, :, None, :], angles)
    rot = _math.quat_to_mat(quat).reshape(len(normal), 4, 3, 3)
    return (*_rotate_frame(cap_pos, cap_mat, contact_pos, rot),
            *_rotate_frame(cyl_pos, cyl_mat, contact_pos, rot.swapaxes(-1, -2)))
