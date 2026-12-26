"""Lumped cloth mass and distributed external loads."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.surface_triangle_deformation.reference import surface_triangle_deformation


class ClothMassLoad(NamedTuple):
    mass: np.ndarray
    inv_mass: np.ndarray
    body_force: np.ndarray
    face_force: np.ndarray
    fixed_load: np.ndarray


def cloth_mass_load(
    reference: np.ndarray, current: np.ndarray, faces: np.ndarray, density, fixed, acceleration, traction
) -> ClothMassLoad:
    """Integrate constant world-space loads on linear triangles (F, 3).

    Positions are (E, V, 3), with shared (V, 3) reference also allowed.
    Density per reference area, boolean fixed flags, body acceleration and
    traction per current area broadcast to (E, F), (E, V), (E, 3) and
    (E, F, 3), respectively. Invalid reference faces contribute nothing;
    current collapse removes only traction.

    Mass and effective inverse mass are (E, V); fixed or massless nodes
    have zero inverse mass. Forces are (E, V, 3) including fixed nodes.
    fixed_load records their applied share, not an opposing reaction.
    """
    if current.ndim != 3 or current.shape[-1] != 3 or reference.shape not in (current.shape, current.shape[1:]):
        raise ValueError('expected matching vertex positions')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= current.shape[1]):
        raise IndexError('face vertex out of bounds')
    fixed = np.broadcast_to(fixed, current.shape[:2])
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed flags')
    geometry = surface_triangle_deformation(reference[..., faces, :], current[:, faces])
    shape = geometry.valid.shape
    density = np.broadcast_to(np.asarray(density, dtype=current.dtype), shape)
    if np.any(density < 0):
        raise ValueError('expected nonnegative area density')
    acceleration = np.broadcast_to(np.asarray(acceleration, dtype=current.dtype), (len(current), 3))
    traction = np.broadcast_to(np.asarray(traction, dtype=current.dtype), (*shape, 3))

    share = np.where(geometry.valid, density * geometry.reference_area / 3, 0)
    area = np.where(geometry.valid, geometry.current_area / 3, 0)
    mass = np.zeros(current.shape[:2], dtype=current.dtype)
    face_force = np.zeros_like(current)
    np.add.at(mass, (slice(None), faces), share[..., None])
    np.add.at(face_force, (slice(None), faces), (area[..., None] * traction)[:, :, None, :])

    inv_mass = np.zeros_like(mass)
    np.divide(1, mass, out=inv_mass, where=~fixed & (mass > 0))
    body_force = mass[..., None] * acceleration[:, None, :]
    fixed_load = np.where(fixed[..., None], body_force + face_force, 0)
    return ClothMassLoad(mass, inv_mass, body_force, face_force, fixed_load)
