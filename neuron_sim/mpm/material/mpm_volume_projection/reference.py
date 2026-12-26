"""Material-local MPM volume projection on an existing particle stencil."""

from typing import NamedTuple

import numpy as np


class VolumeProjectionResult(NamedTuple):
    grid_weight: np.ndarray
    grid_volume: np.ndarray
    grid_volume_ratio: np.ndarray
    projected_volume_ratio: np.ndarray
    deformation_gradient: np.ndarray
    volume_ratio: np.ndarray
    invalid: np.ndarray


def mpm_volume_projection(deformation_gradient, reference_volume, material, node_index, weight,
                          particle_valid, neighbor_valid, nnode, nmaterial, strength=1.0) -> VolumeProjectionResult:
    """Blend det(F) towards the interpolated grid ratio, preserving F / cbrt(det(F)).

    F appends (3, 3) to the (env, particle) material and particle_valid shape.
    Reference volume and strength in [0, 1] broadcast to that shape. Indices,
    weights and neighbor_valid append a slot axis. Only finite positive weights
    participate. The (env, node, material) grids store sums of w V0, w V0 J
    and their ratio (zero on empty nodes). Gather divides by surviving weight.

    Disabled particles, nonpositive or nonfinite J or V0, and missing support
    give invalid=True, zero projection and unchanged F and signed J. Strength
    zero still computes the projection. All real outputs use F's precision.
    """
    dtype = deformation_gradient.dtype
    shape = particle_valid.shape
    blend = np.broadcast_to(np.asarray(strength, dtype=dtype), shape)
    if not np.all((blend >= 0) & (blend <= 1)):
        raise ValueError('strength must be in [0, 1]')
    volume = np.broadcast_to(np.asarray(reference_volume, dtype=dtype), shape)
    weight = np.asarray(weight, dtype=dtype)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        area = np.cross(deformation_gradient[..., 1, :], deformation_gradient[..., 2, :])
        ratio = (deformation_gradient[..., 0, :] * area).sum(axis=-1)
    valid = particle_valid & np.isfinite(ratio) & (ratio > 0) & np.isfinite(volume) & (volume > 0)
    active = valid[..., None] & neighbor_valid & np.isfinite(weight) & (weight > 0)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    phase = material[env, particle]
    if np.any(node < 0) or np.any(node >= nnode):
        raise IndexError('active node index outside grid')
    if np.any(phase < 0) or np.any(phase >= nmaterial):
        raise IndexError('active material index outside grid')

    grid = env, node, phase
    source = env, particle
    weights = weight[active]
    contribution = weights * volume[source]
    grid_weight = np.zeros((len(valid), nnode, nmaterial), dtype=dtype)
    grid_volume = np.zeros_like(grid_weight)
    np.add.at(grid_weight, grid, contribution)
    np.add.at(grid_volume, grid, contribution * ratio[source])
    average = np.zeros_like(grid_weight)
    np.divide(grid_volume, grid_weight, out=average, where=grid_weight > 0)

    support = np.zeros_like(ratio)
    projected = np.zeros_like(ratio)
    np.add.at(support, source, weights)
    np.add.at(projected, source, weights * average[grid])
    np.divide(projected, support, out=projected, where=support > 0)
    invalid = (support == 0) | ~np.isfinite(projected) | (projected <= 0)
    projected[invalid] = 0
    change = ~invalid & (blend > 0) & (projected != ratio)
    original = ratio[change]
    fraction = blend[change]
    ratio[change] = (1 - fraction) * original + fraction * projected[change]
    corrected = deformation_gradient.copy()
    corrected[change] *= np.cbrt(ratio[change] / original)[:, None, None]
    return VolumeProjectionResult(grid_weight, grid_volume, average, projected, corrected, ratio, invalid)
