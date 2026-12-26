# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_primitive.py (MuJoCo 4.1.0).
# Changes: batched pairs, C normals.
"""Sphere-sphere narrow phase with one candidate per pair."""

import numpy as np

from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere.static import BINDING, tables
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.primitives.vector_math import reference as _math

__all__ = ['BINDING', '_sphere_sphere', 'candidates', 'run']


def _sphere_sphere(pos1, radius1, pos2, radius2, axis1=None, axis2=None):
    """Return signed gap, surface midpoint and unit normal (optional geom z axes)."""
    normal, length = _math.normalize_with_norm(pos2 - pos1)
    if axis1 is not None and axis2 is not None:
        normal = np.where((length < 1e-15)[..., None], _math.normalize(np.cross(axis1, axis2)), normal)
    dist = length - radius1 - radius2
    pos = pos1 + normal * (radius1 + 0.5 * dist)[..., None]
    return dist, pos, normal


def candidates(m, d):
    model = m.cast(d.dtype)
    table = tables(model)
    if table is None:
        return d
    family, (first, second) = table
    axes = d.geom_xmat[..., 2]
    dist, pos, normal = _sphere_sphere(d.geom_xpos[:, first], model.geom_size[first, 0],
                                       d.geom_xpos[:, second], model.geom_size[second, 0],
                                       axes[:, first], axes[:, second])
    cand_dist, cand_pos, cand_frame = d.cand_dist.copy(), d.cand_pos.copy(), d.cand_frame.copy()
    cand_dist[:, family.slots] = dist
    cand_pos[:, family.slots] = pos
    cand_frame[:, family.slots] = _math.make_frame(normal)
    return d.replace(cand_dist=cand_dist, cand_pos=cand_pos, cand_frame=cand_frame)


def run(m, d):
    """Evaluate this family in isolation, without requiring a prior broadphase."""
    model = m.cast(d.dtype)
    result = candidates(model, d)
    if result is d:
        return d
    family, _ = tables(model)
    eligible = d.pair_hit.copy()
    eligible[:, family.pairs] = True
    return _contact_compact.compact(model, result.replace(pair_hit=eligible)).replace(pair_hit=d.pair_hit)
