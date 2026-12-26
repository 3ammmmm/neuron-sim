"""Orthotropic membrane loads from a prescribed stress-free cut pattern."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.surface_green_strain import surface_green_strain


class ClothPrestress(NamedTuple):
    target_metric: np.ndarray
    strain: np.ndarray
    elastic_strain: np.ndarray
    tension: np.ndarray
    energy: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


def cloth_prestress(
    reference: np.ndarray, current: np.ndarray, faces: np.ndarray, warp, weft, shear,
    warp_scale=1, weft_scale=1, initial_shear=0, fixed=False,
) -> ClothPrestress:
    """Evaluate static UVs (V,2) or (T,3,2) on positions (E,V,3) and faces (T,3).

    Material inputs broadcast to (E,T). The stress-free map P scales u,v
    then shears u by initial_shear times scaled v. Its UV metric is P.T @ P.
    Green strains use F from the original cut and Fe = F @ inv(P), respectively.
    Tension stores signed elastic second Piola components (uu, vv, uv),
    conjugate to (Euu, Evv, 2Euv) per original unsigned UV area.

    Face outputs start with (E,T); face_force follows corner order. All
    corner loads accumulate in node_force; reaction cancels the sum only
    where fixed broadcasts true to (E,V). Zero UV edges or angle sine <=
    dtype epsilon give zero face fields and false validity.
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
    fixed = np.broadcast_to(fixed, current.shape[:2])
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')

    shape = (len(current), len(faces))

    def material(value):
        field = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.isfinite(field).all():
            raise ValueError('expected finite material parameters')
        return field

    stiffness = np.stack([material(value) for value in (warp, weft, shear)], axis=-1)
    if np.any(stiffness < 0):
        raise ValueError('expected nonnegative stiffness')
    warp_scale, weft_scale, skew = map(material, (warp_scale, weft_scale, initial_shear))
    if np.any(warp_scale <= 0) or np.any(weft_scale <= 0):
        raise ValueError('expected positive rest scales')

    first, second = np.moveaxis(reference[:, 1:] - reference[:, :1], 1, 0)
    det = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    scale = np.hypot.reduce(first, axis=-1) * np.hypot.reduce(second, axis=-1)
    usable = np.abs(det) > np.finfo(dtype).eps * scale
    valid = np.broadcast_to(usable, shape)
    adj = np.stack((second[:, 1], -second[:, 0], -first[:, 1], first[:, 0]), axis=-1)
    inverse = adj.reshape(-1, 2, 2) / np.where(usable, det, 1)[:, None, None]
    inverse[~usable] = 0
    corners = np.where(valid[..., None, None], current[:, faces], 0)
    edges = (corners[:, :, 1:] - corners[:, :, :1]).swapaxes(-1, -2)
    strain = surface_green_strain(edges @ inverse, valid)

    rest = np.zeros((*shape, 2, 2), dtype=dtype)
    rest[..., 0, 0] = warp_scale
    rest[..., 1, 1] = weft_scale
    rest[..., 0, 1] = skew * weft_scale
    metric = np.where(valid[..., None, None], rest.swapaxes(-1, -2) @ rest, 0)
    unscale = np.zeros_like(rest)
    unscale[..., 0, 0] = 1 / warp_scale
    unscale[..., 1, 1] = 1 / weft_scale
    unscale[..., 0, 1] = -skew / warp_scale
    basis = inverse @ unscale
    elastic = edges @ basis
    elastic_strain = surface_green_strain(elastic, valid)
    modes = np.stack((elastic_strain[..., 0, 0], elastic_strain[..., 1, 1], 2 * elastic_strain[..., 0, 1]), axis=-1)
    tension = stiffness * modes
    area = np.where(usable, 0.5 * np.abs(det), 0)
    energy = 0.5 * area * np.sum(tension * modes, axis=-1)
    stress = tension[..., [0, 2, 2, 1]].reshape(*shape, 2, 2)
    ends = -area[:, None, None] * (basis @ (elastic @ stress).swapaxes(-1, -2))
    face_force = np.concatenate((-ends.sum(axis=2, keepdims=True), ends), axis=2)
    node_force = np.zeros_like(current)
    np.add.at(node_force, (slice(None), faces), face_force)
    reaction = np.where(fixed[..., None], -node_force, 0)
    return ClothPrestress(metric, strain, elastic_strain, tension, energy, face_force, node_force, reaction, valid)
