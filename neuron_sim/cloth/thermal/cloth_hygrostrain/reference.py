"""Reversible orthotropic swelling of a dry cloth mesh."""

from typing import NamedTuple

import numpy as np


class ClothHygrostrain(NamedTuple):
    stretch: np.ndarray
    reference_metric: np.ndarray
    strain: np.ndarray
    stress: np.ndarray
    energy: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


def _area_data(edges):
    first, second = np.moveaxis(edges, -2, 0)
    det = first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
    scale = np.hypot.reduce(first, axis=-1) * np.hypot.reduce(second, axis=-1)
    return det, np.abs(det) > np.finfo(edges.dtype).eps * scale


def cloth_hygrostrain(
    reference: np.ndarray, position: np.ndarray, faces: np.ndarray, moisture: np.ndarray,
    alpha_warp, alpha_weft, warp, weft, shear, fixed=False, enabled=True,
) -> ClothHygrostrain:
    """Evaluate (E,V,3) positions and absolute (E,T) dry-basis water ratios.

    Dry UVs (V,2) or (T,3,2) follow the warp and weft of triangles (T,3).
    Coefficients, stiffnesses and enabled broadcast to (E,T); fixed to (E,V).
    From dry edge rows D, stretch s = 1 + alpha * moisture gives the edge
    metric D diag(s²) Dᵀ. Strain is (FᵀF - diag(s²))/2 in dry UV axes;
    stress is its energy conjugate per dry area. No history is advanced.

    Disabled faces, invalid water ratios, nonpositive stretches and dry or
    wet triangles with zero edges or angle sine <= eps contribute zero.
    Face forces follow corner order. Reactions cancel fixed node forces.
    """
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected positions (env, vertex, 3)')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face vertex out of bounds')
    shape = (len(position), len(faces))
    if moisture.shape != shape:
        raise ValueError('expected moisture (env, face)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or reference.dtype != dtype or moisture.dtype != dtype:
        raise TypeError('expected matching float32 or float64 coordinates and moisture')
    if reference.shape == (position.shape[1], 2):
        reference = reference[faces]
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected dry UVs per vertex or face corner')
    fixed = np.broadcast_to(fixed, position.shape[:2])
    enabled = np.broadcast_to(enabled, shape)
    if fixed.dtype != np.bool_ or enabled.dtype != np.bool_:
        raise TypeError('expected boolean masks')

    def material(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    finite = np.isfinite(reference).all(axis=(-2, -1))
    dry = np.where(finite[:, None, None], reference, 0)
    edges = dry[:, 1:] - dry[:, :1]
    det, usable = _area_data(edges)
    points = position[:, faces]
    valid = enabled & usable & np.isfinite(moisture) & (moisture >= 0) & np.isfinite(points).all(axis=(-2, -1))
    alpha = np.stack((material(alpha_warp), material(alpha_weft)), axis=-1)
    valid &= np.isfinite(alpha).all(axis=-1)
    stretch = 1 + np.where(valid[..., None], alpha, 0) * np.where(valid, moisture, 0)[..., None]
    valid &= (stretch > 0).all(axis=-1)
    wet = edges * stretch[..., None, :]
    _, usable_wet = _area_data(wet)
    valid &= usable_wet
    stretch = np.where(valid[..., None], stretch, 0)
    wet = np.where(valid[..., None, None], wet, 0)
    metric = wet @ wet.swapaxes(-1, -2)

    first, second = edges.transpose(1, 0, 2)
    dual = np.stack((second[:, ::-1], -first[:, ::-1]), axis=1)
    dual[..., 1] *= -1
    dual /= np.where(usable, det, 1)[:, None, None]
    corners = np.where(valid[..., None, None], points, 0)
    gradient = (corners[:, :, 1:] - corners[:, :, :1]).swapaxes(-1, -2) @ dual
    strain = (gradient.swapaxes(-1, -2) @ gradient - np.eye(2, dtype=dtype) * stretch[..., None, :]**2) / 2
    moduli = np.stack((material(warp), material(weft), material(shear)), axis=-1)
    moduli = np.where(valid[..., None], moduli, 0)
    if not np.all(np.isfinite(moduli) & (moduli >= 0)):
        raise ValueError('expected finite nonnegative stiffness')
    moduli[..., 2] *= 2
    stress = strain * moduli[..., [0, 2, 2, 1]].reshape(*shape, 2, 2)
    area = np.abs(det) / 2
    energy = area * np.sum(strain * stress, axis=(-2, -1)) / 2
    ends = -area[:, None, None] * (dual @ (gradient @ stress).swapaxes(-1, -2))
    face_force = np.concatenate((-ends.sum(axis=2, keepdims=True), ends), axis=2)
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), faces), face_force)
    reaction = np.where(fixed[..., None], -node_force, 0)
    return ClothHygrostrain(stretch, metric, strain, stress, energy, face_force, node_force, reaction, valid)
