# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_primitive.py (MuJoCo 4.1.0).
# Changes: batched pairs, C projection.
"""Sphere-capsule narrow phase with one candidate per pair."""

import numpy as np

from neuron_sim.contact.narrowphase.narrowphase_sphere_capsule.static import BINDING, tables
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere.reference import _sphere_sphere

__all__ = ['BINDING', 'candidates', 'run']


def candidates(m, d):
    model = m.cast(d.dtype)
    table = tables(model)
    if table is None:
        return d
    family, (sphere, capsule) = table
    axes = d.geom_xmat[..., 2]
    axis = axes[:, capsule]
    center, origin = d.geom_xpos[:, sphere], d.geom_xpos[:, capsule]
    half_length = model.geom_size[capsule, 1]
    offset = np.clip(np.sum((center - origin) * axis, axis=-1), -half_length, half_length)
    nearest = origin + axis * offset[..., None]
    dist, pos, normal = _sphere_sphere(center, model.geom_size[sphere, 0], nearest,
                                       model.geom_size[capsule, 0], axes[:, sphere], axis)
    cand_dist, cand_pos, cand_frame = d.cand_dist.copy(), d.cand_pos.copy(), d.cand_frame.copy()
    cand_dist[:, family.slots] = dist
    cand_pos[:, family.slots] = pos
    cand_frame[:, family.slots] = _math.make_frame(normal)
    return d.replace(cand_dist=cand_dist, cand_pos=cand_pos, cand_frame=cand_frame)


def run(m, d):
    """Compact isolated candidates even when no broadphase has run."""
    model = m.cast(d.dtype)
    result = candidates(model, d)
    if result is d:
        return d
    family, _ = tables(model)
    eligible = d.pair_hit.copy()
    eligible[:, family.pairs] = True
    return _contact_compact.compact(model, result.replace(pair_hit=eligible)).replace(pair_hit=d.pair_hit)
