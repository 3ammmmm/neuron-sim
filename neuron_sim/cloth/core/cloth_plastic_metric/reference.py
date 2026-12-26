"""Tension-only plastic flow in the warp and weft of cloth triangles."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.surface_green_strain import surface_green_strain


class ClothPlasticMetric(NamedTuple):
    strain: np.ndarray
    plastic_stretch: np.ndarray
    elastic_strain: np.ndarray
    stress: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    valid: np.ndarray


def cloth_plastic_metric(
    reference: np.ndarray, current: np.ndarray, faces: np.ndarray, warp, weft, shear,
    warp_yield, weft_yield, plastic_stretch=1, enabled=True,
) -> ClothPlasticMetric:
    """Update a diagonal rest metric on static UVs (V, 2) or (T, 3, 2).

    Positions are (E, V, 3), faces (T, 3). Finite nonnegative stiffnesses
    and Green strain limits and boolean enabled broadcast to (E, T).
    Feed the returned permanent length ratios (E, T, 2) back each step;
    they start at one and their squares form the rest metric. Each axis
    grows just enough to cap its elastic tensile strain. Disabling flow
    freezes history but retains elastic forces, including compression.

    Total and elastic Green strains and elastic second Piola stress end
    in (2, 2). Forces differentiate the cloth_orthotropic energy per original
    area at fixed updated history; face_force follows face order (E, T, 3, 3).
    Zero edges or UV angle sine <= eps give false validity, unchanged
    history and zero response. Current collapse is not UV degeneracy.
    """
    if current.ndim != 3 or current.shape[-1] != 3:
        raise ValueError('expected positions (env, vertex, 3)')
    dtype = current.dtype
    if dtype not in (np.float32, np.float64) or reference.dtype != dtype:
        raise TypeError('expected matching float32 or float64 coordinates')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= current.shape[1]):
        raise IndexError('face vertex out of bounds')
    if reference.shape == (current.shape[1], 2):
        reference = reference[faces]
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected material coordinates per vertex or face corner')

    shape = (len(current), len(faces))
    enabled = np.broadcast_to(enabled, shape)
    if enabled.dtype != np.bool_:
        raise TypeError('expected boolean plasticity switch')
    history = np.broadcast_to(np.asarray(plastic_stretch, dtype=dtype), (*shape, 2))
    if not np.all(np.isfinite(history) & (history >= 1)):
        raise ValueError('permanent length ratios must be finite and at least one')

    def material(value):
        coeff = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(coeff) & (coeff >= 0)):
            raise ValueError('stiffnesses and yield strains must be finite and nonnegative')
        return coeff

    limits = np.stack((material(warp_yield), material(weft_yield)), axis=-1)
    warp, weft, shear = material(warp), material(weft), material(shear)
    first, second = np.moveaxis(reference[:, 1:] - reference[:, :1], 1, 0)
    det = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    scale = np.hypot.reduce(first, axis=-1) * np.hypot.reduce(second, axis=-1)
    usable = np.abs(det) > np.finfo(dtype).eps * scale
    valid = np.broadcast_to(usable, shape)
    adj = np.stack((second[:, 1], -second[:, 0], -first[:, 1], first[:, 0]), axis=-1)
    inverse = (adj / np.where(usable, det, 1)[:, None]).reshape(-1, 2, 2)
    inverse[~usable] = 0
    corners = np.where(valid[..., None, None], current[:, faces], 0)
    gradient = (corners[:, :, 1:] - corners[:, :, :1]).swapaxes(-1, -2) @ inverse
    strain = surface_green_strain(gradient, valid)
    length_sq = np.sum(gradient * gradient, axis=-2)
    required = np.sqrt(length_sq / (1 + 2 * limits))
    updated = np.where((valid & enabled)[..., None], np.maximum(history, required), history)

    elastic = gradient / updated[..., None, :]
    elastic_strain = surface_green_strain(elastic, valid)
    modulus = np.stack((warp, 2 * shear, 2 * shear, weft), axis=-1).reshape(*shape, 2, 2)
    stress = modulus * elastic_strain
    piola = (elastic @ stress) / updated[..., None, :]
    area = np.where(usable, 0.5 * np.abs(det), 0)
    ends = -area[:, None, None] * (inverse @ piola.swapaxes(-1, -2))
    face_force = np.concatenate((-ends.sum(axis=2, keepdims=True), ends), axis=2)
    node_force = np.zeros_like(current)
    np.add.at(node_force, (slice(None), faces), face_force)
    return ClothPlasticMetric(strain, updated, elastic_strain, stress, face_force, node_force, valid)
