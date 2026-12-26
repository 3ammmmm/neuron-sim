"""Constant surface tension on selected tetrahedral boundary triangles."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.loads.fem_surface_load.reference import _boundary


class FemSurfaceEnergy(NamedTuple):
    area: np.ndarray
    area_gradient: np.ndarray
    energy: np.ndarray
    total_energy: np.ndarray
    face_force: np.ndarray
    internal_force: np.ndarray
    reaction: np.ndarray


def fem_surface_energy(tets, faces, position, tension, active=True, fixed=False, *, material=None) -> FemSurfaceEnergy:
    """Compute E = tension * area on current positions (env, node, 3).

    Declare exterior faces once in either winding, using global node IDs.
    Tension and active broadcast to (env, face); with material (face,),
    tension is instead a one-dimensional table indexed by material.
    Internal, inactive and collapsed faces have zero outputs. Gradients
    and negative energy gradients follow (env, face, corner, xyz).
    Internal force includes fixed nodes; reaction cancels it only where
    fixed broadcasts true on (env, node).
    """
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected position (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 positions')
    nenv, nnode = position.shape[:2]
    for indices, width in ((tets, 4), (faces, 3)):
        if indices.ndim != 2 or indices.shape[1] != width or indices.dtype.kind not in 'iu':
            raise ValueError(f'expected integer indices with {width} columns')
        if np.any(indices < 0) or np.any(indices >= nnode):
            raise IndexError('node index out of bounds')
    shape = (nenv, len(faces))
    active = np.broadcast_to(active, shape)
    fixed = np.broadcast_to(fixed, (nenv, nnode))
    if active.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean active and fixed masks')
    tension = np.asarray(tension, dtype=dtype)
    if material is not None:
        material = np.asarray(material)
        if tension.ndim != 1 or material.shape != (len(faces),) or material.dtype.kind not in 'iu':
            raise ValueError('expected tension table and integer material (face,)')
        if np.any(material < 0) or np.any(material >= len(tension)):
            raise IndexError('material index out of bounds')
        tension = tension[material]
    tension = np.broadcast_to(tension, shape)

    exterior, _ = _boundary(tets, faces)
    env, slot = np.nonzero(active[:, exterior])
    face = exterior[slot]
    nodes = (env[:, None], faces[face])
    first, second, third = position[nodes].transpose(1, 0, 2)
    vector = np.cross(second - first, third - first)
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    normal = np.divide(vector, length, out=np.zeros_like(vector), where=length != 0)
    edges = np.stack((second - third, third - first, first - second), axis=1)
    area = np.zeros(shape, dtype=dtype)
    gradient = np.zeros((*shape, 3, 3), dtype=dtype)
    area[env, face] = length[:, 0] / 2
    gradient[env, face] = np.cross(edges, normal[:, None]) / 2

    coefficient = np.where(area > 0, tension, 0)
    if np.any(coefficient < 0) or not np.all(np.isfinite(coefficient)):
        raise ValueError('expected finite nonnegative surface tension')
    energy = coefficient * area
    force = -coefficient[..., None, None] * gradient
    internal = np.zeros_like(position)
    np.add.at(internal, nodes, force[env, face])
    reaction = np.where(fixed[..., None], -internal, 0)
    return FemSurfaceEnergy(area, gradient, energy, energy.sum(axis=1), force, internal, reaction)
