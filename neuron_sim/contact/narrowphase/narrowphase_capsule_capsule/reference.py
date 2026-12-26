# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_primitive.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis, static loops.
"""Capsule–capsule candidates from MuJoCo's mjc_segWeights and mjraw_CapsuleCapsule."""

import numpy as np

from neuron_sim.contact.narrowphase.narrowphase_capsule_capsule.static import BINDING, tables
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere.reference import _sphere_sphere
from neuron_sim.types import Data, Model

__all__ = ['BINDING', 'candidates', 'run']


def _dot(first, second):
    return np.sum(first * second, axis=-1)


def _weights(ab, cd, ca):
    length1, length2 = _dot(ab, ab), _dot(cd, cd)
    dot3, dot4, dot5 = _dot(cd, ca), _dot(ab, ca), _dot(ab, cd)
    point1, point2 = length1 <= 1e-15, length2 <= 1e-15
    denom1, denom2 = np.where(point1, 1, length1), np.where(point2, 1, length2)
    start = np.clip(-dot4 / denom1, 0, 1)
    end = np.clip((dot5 - dot4) / denom1, 0, 1)
    cross = np.cross(ab, cd)
    det = _dot(cross, cross)
    skew = det > 1e-8 * length1 * length2
    parallel = ~(skew | point1 | point2)
    closest = np.clip(_dot(cross, np.cross(cd, ca)) / np.where(skew, det, 1), 0, 1)
    first = np.stack((np.where(skew, closest, 0), np.ones_like(closest)), axis=-1)
    second = (dot5[..., None] * first + dot3[..., None]) / denom2[..., None]
    first = np.where(second < 0, start[..., None], np.where(second > 1, end[..., None], first))
    first = np.where(point1[..., None], 0, np.where(point2[..., None], start[..., None], first))
    second = np.where(point1[..., None], (dot3 / denom2)[..., None], second)
    second = np.where(point2[..., None], 0, np.clip(second, 0, 1))
    return first, second, parallel


def candidates(m: Model, d: Data) -> Data:
    table = tables(m.cast(d.dtype))
    if table is None:
        return d
    slots, first, second, size1, size2, inactive = table
    center1, center2 = d.geom_xpos[:, first], d.geom_xpos[:, second]
    axes = d.geom_xmat[..., 2]
    axis1, axis2 = axes[:, first], axes[:, second]
    half1, half2 = axis1 * size1[:, 1:2], axis2 * size2[:, 1:2]
    start1, start2 = center1 - half1, center2 - half2
    ab, cd = (center1 + half1) - start1, (center2 + half2) - start2
    weight1, weight2, parallel = _weights(ab, cd, start1 - start2)
    pos1 = start1[..., None, :] + weight1[..., None] * ab[..., None, :]
    pos2 = start2[..., None, :] + weight2[..., None] * cd[..., None, :]
    dist, pos, normal = _sphere_sphere(pos1, size1[:, :1], pos2, size2[:, :1],
                                       axis1[..., None, :], axis2[..., None, :])
    frame = _math.make_frame(normal)
    dist[..., 1] = np.where(parallel, dist[..., 1], inactive)
    pos[..., 1, :] = np.where(parallel[..., None], pos[..., 1, :], 0)
    frame[..., 1, :, :] = np.where(parallel[..., None, None], frame[..., 1, :, :], 0)
    cand_dist, cand_pos, cand_frame = d.cand_dist.copy(), d.cand_pos.copy(), d.cand_frame.copy()
    width = slots.stop - slots.start
    cand_dist[:, slots] = dist.reshape(d.nenv, width)
    cand_pos[:, slots] = pos.reshape(d.nenv, width, 3)
    cand_frame[:, slots] = frame.reshape(d.nenv, width, 3, 3)
    return d.replace(cand_dist=cand_dist, cand_pos=cand_pos, cand_frame=cand_frame)


def run(m: Model, d: Data) -> Data:
    model = m.cast(d.dtype)
    result = candidates(model, d)
    return d if result is d else _contact_compact.compact(model, result)
