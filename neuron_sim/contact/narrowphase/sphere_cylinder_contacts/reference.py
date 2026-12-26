# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_primitive.c (MuJoCo 4.1.0).
# Changes: batched pair poses.
"""Single sphere–cylinder pair in MuJoCo dispatch order."""

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


def contacts(geom_xpos, geom_xmat, geom_size, margin=0, gap=0):
    """Take (env, 2, 3) positions, (env, 2, 3, 3) rotations and static (2, 3) sizes.

    Geom 0 is the sphere. Margin and gap are resolved pair options. Return
    (valid, dist, pos, frame) with one entry per environment; only entries
    selected by valid are contacts. Frame axes are rows, normal first.
    """
    sphere, cylinder = geom_xpos[:, 0], geom_xpos[:, 1]
    axis = geom_xmat[:, 1, :, 2]
    size = np.asarray(geom_size, dtype=sphere.dtype)
    sphere_radius = size[0, 0]
    radius, height = size[1, :2]
    bound = np.asarray(margin, dtype=sphere.dtype) + np.asarray(gap, dtype=sphere.dtype)

    offset = sphere - cylinder
    axial = np.sum(offset * axis, axis=-1)
    projection = axis * axial[:, None]
    radial = offset - projection
    radial_sq = np.sum(radial * radial, axis=-1)
    radial_len = np.sqrt(radial_sq)
    side = np.abs(axial) < height
    cap = radial_sq < radius * radius
    nearer_cap = height - np.abs(axial) < radius - radial_len
    side = side & ~(cap & nearer_cap)
    cap = cap & ~side

    cap_offset = axis * np.where(axial > 0, height, -height)[:, None]
    rim = radial * (radius / np.where(side | cap, 1, radial_len))[:, None]
    center = np.where(side[:, None], projection, cap_offset + rim) + cylinder
    other_radius = np.where(side, radius, 0)
    delta = center - sphere
    length_sq = np.sum(delta * delta, axis=-1)
    normal, length = _math.normalize_with_norm(delta)
    fallback = _math.normalize(np.cross(geom_xmat[:, 0, :, 2], axis))
    normal = np.where((length < 1e-15)[:, None], fallback, normal)
    dist = length - sphere_radius - other_radius
    valid = length_sq <= (bound + sphere_radius + other_radius) ** 2

    cap_normal = np.where((axial > 0)[:, None], -axis, axis)
    cap_depth = np.sum((cylinder + cap_offset - sphere) * cap_normal, axis=-1)
    valid = np.where(cap, cap_depth <= bound + sphere_radius, valid)
    dist = np.where(cap, cap_depth - sphere_radius, dist)
    normal = np.where(cap[:, None], cap_normal, normal)
    pos = sphere + normal * (sphere_radius + 0.5 * dist)[:, None]
    return valid, dist, pos, _math.make_frame(normal)
