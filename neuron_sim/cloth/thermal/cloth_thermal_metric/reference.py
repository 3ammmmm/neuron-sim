"""Orthotropic cloth with a temperature-dependent stress-free metric."""

from typing import NamedTuple

import numpy as np


class ClothThermalMetric(NamedTuple):
    face_temperature: np.ndarray
    stretch: np.ndarray
    reference_metric: np.ndarray
    strain: np.ndarray
    stress: np.ndarray
    energy: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


def cloth_thermal_metric(
    reference: np.ndarray, position: np.ndarray, faces: np.ndarray, temperature: np.ndarray,
    reference_temperature, alpha_warp, alpha_weft, warp, weft, shear, fixed=False,
) -> ClothThermalMetric:
    """Evaluate positions (E,V,3) and temperatures (E,V) on triangles (T,3).

    Static UVs (V,2) or (T,3,2) specify warp and weft. Material parameters
    broadcast to (E,T). At the centroid, stretch = 1 + alpha * (Tmean - T0).
    For baseline UV edge columns D and G = diag(stretch**2), reference_metric
    is D.T @ G @ D in triangle edge coordinates. In UV coordinates the
    elastic strain is (F.T @ F - G)/2, with F measured from the baseline.
    Energy integrates half stress:strain over the original unsigned area.

    Face fields start with (E,T); zero edges or reference angle sine <= eps
    give zero fields and false validity. Corner forces follow faces. Node
    forces include fixed nodes; reaction cancels them only at fixed (E,V).
    """
    if position.ndim != 3 or position.shape[-1] != 3 or temperature.shape != position.shape[:2]:
        raise ValueError('expected positions (env, vertex, 3) and temperatures (env, vertex)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or reference.dtype != dtype or temperature.dtype != dtype:
        raise TypeError('expected matching float32 or float64 coordinates and temperatures')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face vertex out of bounds')
    if reference.shape == (position.shape[1], 2):
        reference = reference[faces]
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected material coordinates per vertex or face corner')
    fixed = np.broadcast_to(fixed, temperature.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')

    edges = reference[:, 1:] - reference[:, :1]
    first, second = edges.transpose(1, 0, 2)
    det = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    scale = np.hypot.reduce(first, axis=-1) * np.hypot.reduce(second, axis=-1)
    usable = np.abs(det) > np.finfo(dtype).eps * scale
    valid = np.broadcast_to(usable, (len(position), len(faces)))
    adjugate = np.stack((second[:, 1], -second[:, 0], -first[:, 1], first[:, 0]), axis=-1)
    inverse = adjugate.reshape(-1, 2, 2) / np.where(usable, det, 1)[:, None, None]
    inverse[~usable] = 0

    def material(value):
        return np.where(valid, np.broadcast_to(np.asarray(value, dtype=dtype), valid.shape), 0)

    mean = np.where(valid, temperature[:, faces].mean(axis=-1), 0)
    alpha = np.stack((material(alpha_warp), material(alpha_weft)), axis=-1)
    stretch = np.where(valid[..., None], 1 + alpha * (mean - material(reference_temperature))[..., None], 0)
    if np.any(valid[..., None] & ((stretch <= 0) | ~np.isfinite(stretch))):
        raise ValueError('expected finite positive thermal stretches')
    target = stretch[..., None, :] * edges
    metric = target @ target.swapaxes(-1, -2)

    corners = np.where(valid[..., None, None], position[:, faces], 0)
    gradient = (corners[:, :, 1:] - corners[:, :, :1]).swapaxes(-1, -2) @ inverse
    strain = (gradient.swapaxes(-1, -2) @ gradient - np.eye(2, dtype=dtype) * stretch[..., None, :]**2) * 0.5
    coupling = 2 * material(shear)
    modulus = np.stack((material(warp), coupling, coupling, material(weft)), axis=-1)
    if not np.all(np.isfinite(modulus) & (modulus >= 0)):
        raise ValueError('expected finite nonnegative stiffness')
    stress = strain * modulus.reshape(*valid.shape, 2, 2)
    area = 0.5 * np.abs(det)
    energy = 0.5 * area * np.sum(stress * strain, axis=(-2, -1))
    ends = -area[:, None, None] * (inverse @ (gradient @ stress).swapaxes(-1, -2))
    face_force = np.concatenate((-ends.sum(axis=2, keepdims=True), ends), axis=2)
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), faces), face_force)
    reaction = np.where(fixed[..., None], -node_force, 0)
    return ClothThermalMetric(mean, stretch, metric, strain, stress, energy, face_force, node_force, reaction, valid)
