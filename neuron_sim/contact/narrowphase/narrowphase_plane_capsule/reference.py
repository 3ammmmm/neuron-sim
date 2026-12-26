# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_primitive.py (MuJoCo 4.1.0).
# Changes: batched slots, C contact frame.
"""Plane–capsule narrow phase."""

import numpy as np

from neuron_sim.contact.narrowphase.narrowphase_plane_capsule.static import BINDING, tables
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.contact.narrowphase.narrowphase_plane_sphere.reference import _plane_sphere

__all__ = ['BINDING', 'candidates', 'run']


def _frame(normal, axis):
    aligned = np.all(normal == axis, axis=-1, keepdims=True) | np.all(normal == -axis, axis=-1, keepdims=True)
    normal = normal * np.reciprocal(_math.norm(normal)[..., None])
    cross = np.cross(normal, axis)
    eps_sqr = 1e-30
    parallel = aligned | (np.sum(cross * cross, axis=-1, keepdims=True) < eps_sqr)
    basis = np.eye(3, dtype=normal.dtype)
    hint = np.where(np.sum(normal[..., 1:] ** 2, axis=-1, keepdims=True) >= eps_sqr, basis[0], basis[1])
    cross = np.where(parallel, np.cross(normal, hint), cross)
    tangent = np.cross(cross, normal)
    tangent *= np.reciprocal(_math.norm(tangent)[..., None])
    return np.stack((normal, tangent, np.cross(normal, tangent)), axis=-2)


def candidates(m, d):
    table = tables(m.cast(d.dtype))
    if table is None:
        return d
    family, planes, capsules, sizes = table
    slots = family.slots
    normal = d.geom_xmat[..., 2][:, planes]
    axis = d.geom_xmat[..., 2][:, capsules]
    center = d.geom_xpos[:, capsules]
    offset = axis * sizes[:, 1:2]
    ends = np.stack((center + offset, center - offset), axis=-2)
    dist, pos = _plane_sphere(normal[..., None, :], d.geom_xpos[:, planes, None, :], ends, sizes[:, :1])
    cand_dist, cand_pos, cand_frame = d.cand_dist.copy(), d.cand_pos.copy(), d.cand_frame.copy()
    width = slots.stop - slots.start
    cand_dist[:, slots] = dist.reshape(d.nenv, width)
    cand_pos[:, slots] = pos.reshape(d.nenv, width, 3)
    cand_frame[:, slots] = np.repeat(_frame(normal, axis), 2, axis=1)
    return d.replace(cand_dist=cand_dist, cand_pos=cand_pos, cand_frame=cand_frame)


def run(m, d):
    """Compact this family's candidates without requiring a preceding broadphase."""
    model = m.cast(d.dtype)
    updated = candidates(model, d)
    if updated is d:
        return d
    family, _, _, _ = tables(model)
    eligible = d.pair_hit.copy()
    eligible[:, family.pairs] = True
    return _contact_compact.compact(model, updated.replace(pair_hit=eligible)).replace(pair_hit=d.pair_hit)
