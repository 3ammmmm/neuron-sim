"""Local internal forces for linear tetrahedra, before nodal assembly."""

import numpy as np

from neuron_sim.fem.core.fem_tet_deformation import _edges


def fem_element_force(
    reference: np.ndarray, tets: np.ndarray, first_piola: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Return (env, tet, 4, 3) forces in each index row's local order.

    For Dm = [X1-X0, X2-X0, X3-X0] and V0 = |det(Dm)|/6, each
    force column is -V0 P grad_X N_a. Gradients 1..3 are rows of
    inv(Dm); gradient 0 is their negative sum. Invalid stress slots
    give zero, but the static reference mesh must be nondegenerate.
    """
    if reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError('expected reference (node, 3)')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices (tet, 4)')
    if np.any(tets < 0) or np.any(tets >= len(reference)):
        raise IndexError('tetrahedron node index out of bounds')
    if first_piola.ndim != 4 or first_piola.shape[1:] != (len(tets), 3, 3):
        raise ValueError('expected first Piola stress (env, tet, 3, 3)')
    if reference.dtype not in (np.float32, np.float64) or first_piola.dtype != reference.dtype:
        raise TypeError('coordinates and stress must share a float32 or float64 dtype')
    valid = np.broadcast_to(valid, first_piola.shape[:2])
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean reference validity')

    first, second, third = np.moveaxis(_edges(reference, tets), -1, 0)
    normals = np.stack((np.cross(second, third), np.cross(third, first), np.cross(first, second)), axis=1)
    determinant = np.sum(first * normals[:, 0], axis=-1)
    volume = np.abs(determinant) / 6
    if np.any(volume == 0) or not np.all(np.isfinite(volume)):
        raise ValueError('zero or non-finite reference volume')

    gradients = normals / determinant[:, None, None]
    gradients = np.concatenate((-gradients.sum(axis=1, keepdims=True), gradients), axis=1)
    forces = np.zeros((*valid.shape, 4, 3), dtype=reference.dtype)
    env, elem = np.nonzero(valid)
    columns = first_piola[env, elem] @ gradients[elem].swapaxes(-1, -2)
    forces[env, elem] = -volume[elem, None, None] * columns.swapaxes(-1, -2)
    return forces
