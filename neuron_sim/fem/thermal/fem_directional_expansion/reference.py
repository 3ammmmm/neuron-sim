"""Multiplicative thermal expansion in tetrahedral material axes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.material.fem_first_piola import fem_first_piola
from neuron_sim.fem.core.fem_green_strain.reference import fem_green_strain
from neuron_sim.fem.material.fem_stvk_stress.reference import fem_stvk_stress
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


class FemDirectionalExpansion(NamedTuple):
    element_temperature: np.ndarray
    thermal_strain: np.ndarray
    thermal_gradient: np.ndarray
    mechanical_gradient: np.ndarray
    mechanical_strain: np.ndarray
    second_piola: np.ndarray
    first_piola: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray
    reaction: np.ndarray


def fem_directional_expansion(
    reference, tets, current, temperature, reference_temperature, axes, alpha, lame_lambda, lame_mu, fixed,
) -> FemDirectionalExpansion:
    """Evaluate prescribed positions (env, node, 3) and temperatures (env, node).

    Columns of axes (tet, 3, 3) are unoriented orthonormal reference directions.
    Each alpha (tet, 3) times centroid temperature change gives engineering
    thermal strain along one column. F = F_mech F_thermal. StVK energy is per
    original volume, so both Piola stresses refer to the original tetrahedron.
    Reference temperatures and Lamé parameters are (tet,); floats share one
    precision. Boolean fixed broadcasts to current and selects world components.
    """
    gradient, _, _ = tet_gradients(reference, tets, current)
    if temperature.shape != current.shape[:2] or reference_temperature.shape != (len(tets),):
        raise ValueError('expected temperature (env, node) and reference temperature (tet,)')
    if axes.shape != (len(tets), 3, 3) or alpha.shape != (len(tets), 3):
        raise ValueError('expected axes (tet, 3, 3) and alpha (tet, 3)')
    if any(field.dtype != current.dtype for field in (temperature, reference_temperature, axes, alpha)):
        raise TypeError('thermal inputs must match coordinate dtype')
    fixed = np.broadcast_to(fixed, current.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')

    identity = np.eye(3, dtype=current.dtype)
    transpose = axes.swapaxes(-1, -2)
    if not np.isfinite(axes).all() or np.any(np.abs(transpose @ axes - identity) > 16 * np.finfo(current.dtype).eps):
        raise ValueError('expected finite orthonormal material axes')
    centroid = temperature[:, tets].mean(axis=-1)
    extension = (centroid - reference_temperature)[..., None] * alpha
    if not np.isfinite(extension).all() or np.any(extension <= -1):
        raise ValueError('expected finite positive thermal stretches')
    thermal_strain = (axes * extension[..., None, :]) @ transpose
    thermal = identity + thermal_strain
    inverse = identity - (axes * (extension / (1 + extension))[..., None, :]) @ transpose
    mechanical = gradient @ inverse
    strain = fem_green_strain(mechanical, True)
    stress = fem_stvk_stress(strain, lame_lambda, lame_mu, True)
    second = inverse @ stress @ inverse.swapaxes(-1, -2)
    first = fem_first_piola(gradient, second, True)
    local = fem_element_force(reference, tets, first, True)
    nodal = np.zeros_like(current)
    np.add.at(nodal, (slice(None), tets), local)
    return FemDirectionalExpansion(
        centroid, thermal_strain, thermal, mechanical, strain, second, first, local, nodal, np.where(fixed, -nodal, 0),
    )
