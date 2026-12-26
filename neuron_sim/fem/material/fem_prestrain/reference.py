"""Multiplicative stress-free deformation of St. Venant–Kirchhoff tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.material.fem_first_piola import fem_first_piola
from neuron_sim.fem.core.fem_green_strain.reference import fem_green_strain
from neuron_sim.fem.material.fem_stvk_stress.reference import fem_stvk_stress
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


class FemPrestrain(NamedTuple):
    valid: np.ndarray
    elastic_gradient: np.ndarray
    elastic_strain: np.ndarray
    energy: np.ndarray
    second_piola: np.ndarray
    first_piola: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray
    reaction: np.ndarray


def directional_prestrain(direction, stretch):
    """Stretch stress-free lengths along (tet, 3) directions by (tet,) factors."""
    if stretch.ndim != 1 or direction.shape != (len(stretch), 3):
        raise ValueError('expected direction (tet, 3) and stretch (tet,)')
    if direction.dtype not in (np.float32, np.float64) or stretch.dtype != direction.dtype:
        raise TypeError('direction and stretch must share a float32 or float64 dtype')
    length = np.linalg.norm(direction, axis=-1)
    if not np.all(np.isfinite(length) & (length > 0) & np.isfinite(stretch) & (stretch > 0)):
        raise ValueError('expected finite nonzero directions and finite positive stretches')
    axis = direction / length[:, None]
    projection = axis[:, :, None] * axis[:, None, :]
    return np.eye(3, dtype=direction.dtype) + (stretch - 1)[:, None, None] * projection


def fem_prestrain(reference, tets, current, prestrain, lame_lambda, lame_mu, fixed) -> FemPrestrain:
    """Evaluate F = Fe G at prescribed positions (env, node, 3).

    G (tet, 3, 3) maps original to stress-free material vectors. Nonfinite
    or nonpositive-determinant maps have valid[tet] false and zero response.
    Energy (env, tet) uses original volume and Lamé parameters (tet,).
    Second Piola is conjugate to elastic Green strain; first Piola is dW/dF
    per original volume. All tensors have shape (env, tet, 3, 3).
    Local forces follow tets order. Static reactions oppose assembled forces
    on fixed nodes (broadcast to env, node) or axes (env, node, 3).
    """
    gradient, volume, _ = tet_gradients(reference, tets, current)
    if prestrain.shape != (len(tets), 3, 3):
        raise ValueError('expected prestrain (tet, 3, 3)')
    if prestrain.dtype != current.dtype:
        raise TypeError('prestrain must match coordinate dtype')
    fixed = np.asarray(fixed)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')
    if fixed.ndim < 3:
        fixed = np.broadcast_to(fixed, current.shape[:2])[..., None]
    fixed = np.broadcast_to(fixed, current.shape)

    finite = np.isfinite(prestrain).all(axis=(-2, -1))
    first, second, third = np.moveaxis(np.where(finite[:, None, None], prestrain, 0), -1, 0)
    adjugate = np.stack((np.cross(second, third), np.cross(third, first), np.cross(first, second)), axis=1)
    determinant = np.sum(first * adjugate[:, 0], axis=-1)
    valid = np.isfinite(determinant) & (determinant > 0)
    inverse = np.zeros_like(prestrain)
    inverse[valid] = adjugate[valid] / determinant[valid, None, None]
    elastic = gradient @ inverse
    strain = fem_green_strain(elastic, valid)
    stress = fem_stvk_stress(strain, lame_lambda, lame_mu, valid)
    energy = 0.5 * volume * np.sum(strain * stress, axis=(-2, -1))
    piola = fem_first_piola(elastic, stress, valid) @ inverse.swapaxes(-1, -2)
    local = fem_element_force(reference, tets, piola, valid)
    nodal = np.zeros_like(current)
    np.add.at(nodal, (slice(None), tets), local)
    reaction = np.where(fixed, -nodal, 0)
    return FemPrestrain(valid, elastic, strain, energy, stress, piola, local, nodal, reaction)
