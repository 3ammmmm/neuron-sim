# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_primitive.c (MuJoCo 4.1.0).
# Changes: batched fixed slots.
"""Plane–cylinder candidates in MuJoCo generation order."""

import numpy as np

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.static import BINDING, tables
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.types import Data, Model

__all__ = ['BINDING', 'candidates', 'run']


def candidates(m: Model, d: Data) -> Data:
    family = tables(m.cast(d.dtype))
    if family is None:
        return d
    slots, plane, cylinder, size, margin, includemargin = family
    normal = d.geom_xmat[..., 2][:, plane]
    rotation = d.geom_xmat[:, cylinder]
    center = d.geom_xpos[:, cylinder]
    axis = rotation[..., 2]
    projection = np.sum(normal * axis, axis=-1)
    axis = np.where(projection[..., None] > 0, -axis, axis)
    dist0 = np.sum((center - d.geom_xpos[:, plane]) * normal, axis=-1)

    radial = np.cross(axis, np.cross(axis, normal))
    length_sq = np.sum(radial * radial, axis=-1, keepdims=True)
    tilted = length_sq >= (1e-12 if d.dtype == np.float32 else 1e-30)
    radial = np.where(tilted, radial / np.sqrt(np.where(tilted, length_sq, 1)), rotation[..., 0]) * size[:, :1]
    prjvec = np.sum(radial * normal, axis=-1)
    axis = axis * size[:, 1:2]
    prjaxis = -np.abs(projection) * size[:, 1]
    side = _math.normalize(np.cross(radial, axis)) * (size[:, :1] * (3**0.5 / 2))
    side_dist = dist0 + prjaxis - 0.5 * prjvec
    dist = np.stack((dist0 + prjaxis + prjvec, dist0 - prjaxis + prjvec, side_dist, side_dist), axis=-1)
    generated = (dist[..., :1] <= margin[:, None]) & (dist <= margin[:, None])
    support = np.stack((center + radial + axis, center + radial - axis,
                        center + side + axis - 0.5 * radial, center - side + axis - 0.5 * radial), axis=-2)
    pos = support - 0.5 * dist[..., None] * normal[..., None, :]

    cand_dist, cand_pos, cand_frame = d.cand_dist.copy(), d.cand_pos.copy(), d.cand_frame.copy()
    inactive = np.maximum(includemargin, CONTACT_INACTIVE_DIST)
    cand_dist[:, slots] = np.where(generated, dist, inactive[:, None]).reshape(d.nenv, -1)
    cand_pos[:, slots] = np.where(generated[..., None], pos, 0).reshape(d.nenv, -1, 3)
    frame = _math.make_frame(normal)[..., None, :, :]
    cand_frame[:, slots] = np.where(generated[..., None, None], frame, 0).reshape(d.nenv, -1, 3, 3)
    return d.replace(cand_dist=cand_dist, cand_pos=cand_pos, cand_frame=cand_frame)


def run(m: Model, d: Data) -> Data:
    model = m.cast(d.dtype)
    result = candidates(model, d)
    return d if result is d else _contact_compact.compact(model, result)
