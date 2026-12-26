"""Rotation-aware transfer of MPM material history and spatial internal forces."""

from typing import NamedTuple

import numpy as np


class HistoryRemapResult(NamedTuple):
    deformation_gradient: np.ndarray
    plastic_strain: np.ndarray
    equivalent_plastic_strain: np.ndarray
    piola: np.ndarray
    kirchhoff: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray


def _polar_mean(gradient, weight, usable):
    dtype = gradient.dtype
    identity = np.eye(3, dtype=dtype)
    left, scale, right = np.linalg.svd(np.where(usable[..., None, None], gradient, identity))
    rotation = left @ right
    cutoff = 3 * np.finfo(dtype).eps
    proper = (np.linalg.det(rotation) > 0) & (scale[..., 2] > cutoff * scale[..., 0])
    stretch = right.swapaxes(-1, -2) @ (scale[..., None] * right)
    mean = np.einsum('ets,esij->etij', weight, rotation)
    left, scale, right = np.linalg.svd(mean)
    sign = np.sign(np.linalg.det(left @ right))
    unique = scale[..., 1] + sign * scale[..., 2] > cutoff
    left[..., 2] *= sign[..., None]
    target_rotation = left @ right
    target_stretch = np.einsum('ets,esij->etij', weight, stretch)
    return target_rotation @ target_stretch, unique, proper


def mpm_history_remap(deformation_gradient, plastic_strain, equivalent_plastic_strain, source_material,
                      target_weight, target_material, reference_volume, lame_lambda, shear_modulus,
                      node_index, weight_gradient, neighbor_valid, nnode) -> HistoryRemapResult:
    """Transfer intensive history without taking a plastic loading step.

    target_weight[env,target,source] contains nonnegative relative contributions.
    Source and target material IDs are nonnegative; negative IDs disable slots.
    Source F and symmetric deviatoric plastic strain append (3,3) to source IDs;
    accumulated equivalent strain has the ID shape. Plastic strain is expressed
    in the common material frame, not in spatial axes. For F_s = R_s U_s, take
    the nearest proper rotation R to the weighted R_s. Align each F_s by
    R R_s.T before averaging, equivalently F = R mean(U_s).

    Target V0 and Lamé coefficients broadcast to target IDs. Recompute StVK
    stress from elastic Green strain (F.T F - I)/2 - plastic_strain. Spatial
    gradients append (slot,3), node indices and masks append (slot,). Invalid
    rows (including ambiguous rotation means) emit zeros and valid=False.
    """
    dtype = deformation_gradient.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (plastic_strain, equivalent_plastic_strain, target_weight, weight_gradient)
    ):
        raise TypeError('expected shared float32 or float64 precision')
    if neighbor_valid.dtype != np.bool_ or any(
        field.dtype.kind != 'i' for field in (source_material, target_material, node_index)
    ):
        raise TypeError('expected signed indices and boolean neighbor mask')
    if (target_weight.ndim != 3 or target_material.shape != target_weight.shape[:2]
            or source_material.shape != target_weight.shape[::2]
            or equivalent_plastic_strain.shape != source_material.shape
            or deformation_gradient.shape != (*source_material.shape, 3, 3)
            or plastic_strain.shape != deformation_gradient.shape
            or node_index.ndim != 3 or node_index.shape[:2] != target_material.shape
            or neighbor_valid.shape != node_index.shape or weight_gradient.shape != (*node_index.shape, 3)):
        raise ValueError('inconsistent history, weight or grid axes')

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), target_material.shape)

    volume, lame, shear = map(field, (reference_volume, lame_lambda, shear_modulus))
    valid = (target_material >= 0) & np.isfinite(volume) & (volume > 0)
    valid &= np.isfinite(lame) & np.isfinite(shear) & (shear >= 0) & (lame >= -2 * shear / 3)
    valid &= (np.isfinite(target_weight) & (target_weight >= 0)).all(axis=-1)
    weight = np.where(valid[..., None], target_weight, 0)
    peak = weight.max(axis=-1, initial=0, keepdims=True)
    valid &= peak[..., 0] > 0
    weight /= np.where(peak > 0, peak, 1)
    weight /= np.where(valid[..., None], weight.sum(axis=-1, keepdims=True), 1)

    alpha = equivalent_plastic_strain
    usable = (source_material >= 0) & np.isfinite(alpha) & (alpha >= 0)
    usable &= np.isfinite(deformation_gradient).all(axis=(-2, -1)) & np.isfinite(plastic_strain).all(axis=(-2, -1))
    clean = np.where(usable[..., None, None], plastic_strain, 0)
    tolerance = 3 * np.finfo(dtype).eps * (1 + np.abs(clean).max(axis=(-2, -1)))
    usable &= np.abs(clean.trace(axis1=-2, axis2=-1)) <= tolerance
    usable &= np.abs(clean - clean.swapaxes(-1, -2)).max(axis=(-2, -1)) <= tolerance
    gradient, unique, proper = _polar_mean(deformation_gradient, weight, usable)
    usable &= proper
    same = source_material[:, None, :] == target_material[..., None]
    valid &= unique & ((target_weight == 0) | (same & usable[:, None, :])).all(axis=-1)
    ratio = np.linalg.det(gradient)
    valid &= np.isfinite(ratio) & (ratio > 0)
    gradient[~valid] = 0
    weight[~valid] = 0
    plastic = np.einsum('ets,esij->etij', weight, np.where(usable[..., None, None], plastic_strain, 0))
    accumulated = np.einsum('ets,es->et', weight, np.where(usable, alpha, 0))

    identity = np.eye(3, dtype=dtype)
    active_gradient = gradient[valid]
    strain = (active_gradient.swapaxes(-1, -2) @ active_gradient - identity) / 2 - plastic[valid]
    pressure = lame[valid] * strain.trace(axis1=-2, axis2=-1)
    piola = np.zeros_like(gradient)
    piola[valid] = active_gradient @ (pressure[:, None, None] * identity + 2 * shear[valid, None, None] * strain)
    kirchhoff = piola @ gradient.swapaxes(-1, -2)

    active = valid[..., None] & neighbor_valid & np.any(weight_gradient != 0, axis=-1)
    env, target, slot = np.nonzero(active)
    node = node_index[env, target, slot]
    if np.any(node < 0) or np.any(node >= nnode):
        raise IndexError('active node index outside grid')
    force = np.zeros_like(weight_gradient)
    force[active] = -volume[env, target, None] * (kirchhoff[env, target] @ weight_gradient[active, :, None])[..., 0]
    grid = np.zeros((len(valid), nnode, 3), dtype=dtype)
    np.add.at(grid, (env, node), force[active])
    return HistoryRemapResult(gradient, plastic, accumulated, piola, kirchhoff, force, grid, valid)
