"""Static-pose pair tests (sphere, plane and world-AABB filters).

Based on MuJoCo C engine_collision_driver.c and MuJoCo Warp collision_driver.py.
"""

import numpy as np

from neuron_sim.contact.core.broadphase.static import BINDING, tables

__all__ = ['BINDING', 'run']


def _matvec3(matrix, vector):
    products = matrix * vector[:, None, :]
    return (products[..., 0] + products[..., 1]) + products[..., 2]


def run(m, d):
    model = m.cast(d.dtype)
    pairs, plane, hfield, margin, radius = tables(model)
    first, second = pairs.T
    center = d.geom_xpos + _matvec3(d.geom_xmat, model.geom_aabb[:, :3])
    extent = _matvec3(np.abs(d.geom_xmat), model.geom_aabb[:, 3:])
    box_hit = np.all(np.abs(center[:, second] - center[:, first]) <=
                     extent[:, first] + extent[:, second] + margin[:, None], axis=-1)
    delta = d.geom_xpos[:, second] - d.geom_xpos[:, first]
    sphere_hit = np.linalg.vector_norm(delta, axis=-1) <= radius
    distance = np.sum(delta * d.geom_xmat[..., 2][:, first], axis=-1)
    hit = np.where(plane, distance <= model.geom_rbound[second] + margin, box_hit & (hfield | sphere_hit))
    return d.replace(pair_hit=hit, broadphase_geom=np.where(hit[..., None], pairs, -1))
