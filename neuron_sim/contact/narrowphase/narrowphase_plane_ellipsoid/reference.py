# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_primitive.py (MuJoCo 4.1.0).
# Changes: batched environments and pairs.
"""One signed-distance candidate per plane–ellipsoid pair."""

import numpy as np

from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.static import BINDING, tables
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.types import Data, Model

__all__ = ['BINDING', 'candidates', 'run']


def candidates(m: Model, d: Data) -> Data:
    family = tables(m.cast(d.dtype))
    if family is None:
        return d
    slots, plane, ellipsoid, size = family
    normal = d.geom_xmat[..., 2][:, plane]
    rotation = d.geom_xmat[:, ellipsoid]
    local_support = -size * _math.normalize(np.vecmat(normal, rotation) * size)
    support = d.geom_xpos[:, ellipsoid] + np.matvec(rotation, local_support)
    dist = np.sum(normal * (support - d.geom_xpos[:, plane]), axis=-1)

    cand_dist, cand_pos, cand_frame = d.cand_dist.copy(), d.cand_pos.copy(), d.cand_frame.copy()
    cand_dist[:, slots] = dist
    cand_pos[:, slots] = support - 0.5 * dist[..., None] * normal
    cand_frame[:, slots] = _math.make_frame(normal)
    return d.replace(cand_dist=cand_dist, cand_pos=cand_pos, cand_frame=cand_frame)


def run(m: Model, d: Data) -> Data:
    model = m.cast(d.dtype)
    result = candidates(model, d)
    return d if result is d else _contact_compact.compact(model, result)
