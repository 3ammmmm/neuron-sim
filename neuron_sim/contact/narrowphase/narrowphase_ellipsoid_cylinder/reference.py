# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched support points; batched EPA face map.
"""Scatter the existing single-pair routine's records without compaction."""

import numpy as np

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.narrowphase.narrowphase_ellipsoid_cylinder.static import BINDING, tables
from neuron_sim.contact.narrowphase.ellipsoid_cylinder_pair.reference import ellipsoid_cylinder_pair

__all__ = ['BINDING', 'candidates', 'run']


def candidates(m, d):
    model = m.cast(d.dtype)
    table = tables(model)
    if table is None:
        return d
    start, pairs = table
    distance, position, frame = d.cand_dist.copy(), d.cand_pos.copy(), d.cand_frame.copy()
    for slot, (ellipsoid, cylinder) in enumerate(pairs, start):
        valid, dist, pos, axes = ellipsoid_cylinder_pair(
            d.geom_xpos[:, ellipsoid], d.geom_xmat[:, ellipsoid], model.geom_size[ellipsoid],
            d.geom_xpos[:, cylinder], d.geom_xmat[:, cylinder], model.geom_size[cylinder],
            ccd_iterations=model.opt.ccd_iterations, ccd_tolerance=model.opt.ccd_tolerance)
        distance[:, slot] = np.where(valid, dist, CONTACT_INACTIVE_DIST)
        position[:, slot] = np.where(valid[:, None], pos, 0)
        frame[:, slot] = np.where(valid[:, None, None], axes, 0)
    return d.replace(cand_dist=distance, cand_pos=position, cand_frame=frame)


run = candidates
