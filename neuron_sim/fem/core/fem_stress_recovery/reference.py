"""Current-volume recovery of spatial stress on tetrahedral material patches."""

from typing import NamedTuple

import numpy as np


class FemStressRecovery(NamedTuple):
    element_stress: np.ndarray
    element_valid: np.ndarray
    materials: np.ndarray
    node_volume: np.ndarray
    node_stress: np.ndarray
    node_valid: np.ndarray
    point_stress: np.ndarray
    point_valid: np.ndarray
    traction: np.ndarray
    normal_traction: np.ndarray
    tangential_traction: np.ndarray
    traction_valid: np.ndarray


def fem_stress_recovery(
    nnode, tets, material, volume, gradient, first_piola, valid, owner, weights, normal
) -> FemStressRecovery:
    """Recover Cauchy stress from F and P (env, tet, 3, 3), using reference volume (tet,).

    Boolean valid broadcasts to (env, tet). Nonpositive volumes or Jacobians,
    failed and nonfinite elements contribute nothing. Node fields start with
    (env, node, material slot), slots ordered by sorted unique material IDs.
    node_volume sums incident current volumes, not lumped quarter volumes.

    Each point uses its owner tet's material and local barycentrics (point, 4).
    Owner -1 or a failed owner gives zero stress and traction. Current normals
    (env, point, 3) are normalized; zero or nonfinite normals disable traction
    only. Normal traction is the signed scalar, tangential traction a vector.
    """
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tets (tet, 4)')
    if np.any(tets < 0) or np.any(tets >= nnode):
        raise IndexError('tetrahedron node index out of bounds')
    if material.shape != (len(tets),) or material.dtype.kind not in 'iu' or volume.shape != material.shape:
        raise ValueError('expected one integer material ID and reference volume per tet')
    if gradient.ndim != 4 or gradient.shape[1:] != (len(tets), 3, 3) or first_piola.shape != gradient.shape:
        raise ValueError('expected gradient and first Piola stress (env, tet, 3, 3)')
    if owner.ndim != 1 or owner.dtype.kind not in 'iu' or weights.shape != (len(owner), 4):
        raise ValueError('expected integer owner (point,) and weights (point, 4)')
    if np.any(owner < -1) or np.any(owner >= len(tets)):
        raise IndexError('point owner out of bounds')
    nenv = len(gradient)
    if normal.shape != (nenv, len(owner), 3):
        raise ValueError('expected normal (env, point, 3)')
    dtype = gradient.dtype
    if dtype not in (np.float32, np.float64) or any(
        array.dtype != dtype for array in (volume, first_piola, weights, normal)
    ):
        raise TypeError('floating inputs must share a float32 or float64 dtype')
    valid = np.broadcast_to(valid, gradient.shape[:2])
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean element validity')

    active = valid & (volume > 0) & np.isfinite(volume)
    active &= np.isfinite(gradient).all(axis=(-2, -1)) & np.isfinite(first_piola).all(axis=(-2, -1))
    first, second, third = np.moveaxis(gradient[active], -1, 0)
    jacobian = np.zeros(active.shape, dtype=dtype)
    jacobian[active] = np.sum(first * np.cross(second, third), axis=-1)
    active &= (jacobian > 0) & np.isfinite(jacobian)
    stress = np.zeros_like(gradient)
    stress[active] = (first_piola[active] @ gradient[active].swapaxes(-1, -2)) / jacobian[active, None, None]
    current = np.multiply(volume, jacobian, out=np.zeros_like(jacobian), where=active)

    materials, slot = np.unique(material, return_inverse=True)
    total = np.zeros((nenv, nnode, len(materials)), dtype=dtype)
    nodal = np.zeros((*total.shape, 3, 3), dtype=dtype)
    indices = (slice(None), tets, slot[:, None])
    np.add.at(total, indices, current[..., None])
    np.add.at(nodal, indices, (current[..., None, None] * stress)[:, :, None])
    supported = total > 0
    np.divide(nodal, total[..., None, None], out=nodal, where=supported[..., None, None])

    point = np.zeros((nenv, len(owner), 3, 3), dtype=dtype)
    bound = owner >= 0
    point_valid = np.zeros(point.shape[:2], dtype=bool)
    point_valid[:, bound] = active[:, owner[bound]]
    env, sample = np.nonzero(point_valid)
    element = owner[sample]
    corners = nodal[env[:, None], tets[element], slot[element, None]]
    point[env, sample] = np.sum(weights[sample, :, None, None] * corners, axis=1)

    direction = np.where((point_valid & np.isfinite(normal).all(axis=-1))[..., None], normal, 0)
    length = np.linalg.norm(direction, axis=-1)
    traction_valid = length > 0
    np.divide(direction, length[..., None], out=direction, where=traction_valid[..., None])
    traction = (point @ direction[..., None])[..., 0]
    normal_traction = np.sum(direction * traction, axis=-1)
    tangential = traction - normal_traction[..., None] * direction
    return FemStressRecovery(
        stress, active, materials, total, nodal, supported, point, point_valid,
        traction, normal_traction, tangential, traction_valid,
    )
