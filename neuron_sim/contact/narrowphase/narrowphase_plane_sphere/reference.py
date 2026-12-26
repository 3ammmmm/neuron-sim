# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_primitive.py (MuJoCo 4.1.0).
# Changes: batched candidate slots.
"""Plane–sphere narrow phase."""

import numpy as np

from neuron_sim.contact.narrowphase.narrowphase_plane_sphere.static import BINDING, tables
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.primitives.vector_math import reference as _math

__all__ = ['BINDING', '_plane_sphere', 'candidates', 'run']


def _plane_sphere(plane_normal, plane_pos, sphere_pos, sphere_radius):
    dist = np.sum((sphere_pos - plane_pos) * plane_normal, axis=-1) - sphere_radius
    pos = sphere_pos - plane_normal * (sphere_radius + 0.5 * dist)[..., None]
    return dist, pos


def candidates(m, d):
    table = tables(m.cast(d.dtype))
    if table is None:
        return d
    slots, planes, spheres, radii = table
    normal = d.geom_xmat[..., 2][:, planes]
    dist, pos = _plane_sphere(normal, d.geom_xpos[:, planes], d.geom_xpos[:, spheres], radii)
    cand_dist, cand_pos, cand_frame = d.cand_dist.copy(), d.cand_pos.copy(), d.cand_frame.copy()
    cand_dist[:, slots], cand_pos[:, slots], cand_frame[:, slots] = dist, pos, _math.make_frame(normal)
    return d.replace(cand_dist=cand_dist, cand_pos=cand_pos, cand_frame=cand_frame)


def run(m, d):
    updated = candidates(m, d)
    return d if updated is d else _contact_compact.compact(m.cast(d.dtype), updated)
