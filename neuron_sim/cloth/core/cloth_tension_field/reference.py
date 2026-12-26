"""Tension-only membrane stresses and internal forces on material triangles."""

from typing import NamedTuple

import numpy as np


class ClothTensionField(NamedTuple):
    principal_stress: np.ndarray
    major_projector: np.ndarray
    effective_stress: np.ndarray
    force: np.ndarray
    node_force: np.ndarray
    valid: np.ndarray


def _relax(stress):
    along, across = stress[..., 0, 0], stress[..., 1, 1]
    mean = (along + across) * 0.5
    offset = (along - across) * 0.5
    shear = stress[..., 0, 1]
    radius = np.hypot(offset, shear)
    major, minor = mean + radius, mean - radius
    deviator = np.stack((offset, shear, shear, -offset), axis=-1).reshape(stress.shape)
    identity = np.eye(2, dtype=stress.dtype)
    gap = radius[..., None, None]
    projector = 0.5 * (identity + deviator / np.where(gap > 0, gap, 1))
    projector = np.where(gap > 0, projector, identity)
    tensile = major[..., None, None] * projector
    effective = np.where((minor >= 0)[..., None, None], stress, tensile)
    effective = np.where((major > 0)[..., None, None], effective, 0)
    return np.stack((major, minor), axis=-1), projector, effective


def cloth_tension_field(
    reference: np.ndarray, current: np.ndarray, faces: np.ndarray, stress: np.ndarray,
) -> ClothTensionField:
    """Relax symmetric second Piola stress in the reference UV frame.

    UVs (T, 3, 2) follow faces (T, 3); positions are (E, V, 3). Stress
    broadcasts to (E, T, 2, 2), without the reference area factor. Principal
    values are unrelaxed, largest first. The major eigenspace projector is
    identity at a repeated root. Only mixed signs require a direction to
    reconstruct the stress. Forces are in world coordinates, in face order
    (E, T, 3, 3) and accumulated in vertex order (E, V, 3).

    Zero reference edges or angle sine <= dtype epsilon give false validity
    and zero outputs. Current collapse alone does not invalidate a face.
    """
    if current.ndim != 3 or current.shape[-1] != 3:
        raise ValueError('expected positions (env, vertex, 3)')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= current.shape[1]):
        raise IndexError('face vertex out of bounds')
    if reference.shape != (len(faces), 3, 2) or stress.shape[-2:] != (2, 2):
        raise ValueError('expected UV triangles (face, 3, 2) and stress (..., 2, 2)')
    dtype = current.dtype
    if dtype not in (np.float32, np.float64) or reference.dtype != dtype or stress.dtype != dtype:
        raise TypeError('expected matching float32 or float64 coordinates and stress')

    first, second = np.moveaxis(reference[:, 1:] - reference[:, :1], 1, 0)
    det = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    scale = np.hypot.reduce(first, axis=-1) * np.hypot.reduce(second, axis=-1)
    usable = np.abs(det) > np.finfo(dtype).eps * scale
    valid = np.broadcast_to(usable, (len(current), len(faces)))
    mask = valid[..., None, None]
    stress = np.where(mask, np.broadcast_to(stress, valid.shape + (2, 2)), 0)
    if not np.array_equal(stress[..., 0, 1], stress[..., 1, 0]):
        raise ValueError('expected symmetric stress')
    principal, projector, effective = _relax(stress)

    adjugate = np.stack((second[:, 1], -second[:, 0], -first[:, 1], first[:, 0]), axis=-1)
    inverse = (adjugate / np.where(usable, det, 1)[:, None]).reshape(-1, 2, 2)
    points = np.where(mask, current[:, faces], 0)
    gradient = (points[:, :, 1:] - points[:, :, :1]).swapaxes(-1, -2) @ inverse
    piola = gradient @ effective
    ends = -0.5 * np.abs(det)[:, None, None] * (inverse @ piola.swapaxes(-1, -2))
    force = np.concatenate((-ends.sum(axis=2, keepdims=True), ends), axis=2)
    node_force = np.zeros_like(current)
    np.add.at(node_force, (slice(None), faces), force)
    return ClothTensionField(principal, np.where(mask, projector, 0), effective, force, node_force, valid)
