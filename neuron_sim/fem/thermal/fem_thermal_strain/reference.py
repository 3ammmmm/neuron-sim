"""Thermoelastic St. Venant–Kirchhoff response of linear tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.material.fem_first_piola import fem_first_piola
from neuron_sim.fem.core.fem_green_strain.reference import fem_green_strain
from neuron_sim.fem.material.fem_stvk_stress.reference import fem_stvk_stress
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


class FemThermalStrain(NamedTuple):
    element_temperature: np.ndarray
    thermal_strain: np.ndarray
    elastic_strain: np.ndarray
    second_piola: np.ndarray
    first_piola: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray
    reaction: np.ndarray


def fem_thermal_strain(
    reference, tets, current, temperature, reference_temperature, alpha, lame_lambda, lame_mu, fixed,
) -> FemThermalStrain:
    """Evaluate prescribed positions (env, node, 3) and temperatures (env, node).

    Reference temperature, expansion coefficient and Lamé parameters are (tet,)
    and share the coordinates' float32/64 dtype. The centroid temperature
    (env, tet) gives an isotropic Green strain alpha * (T - Tref) I.
    Strains and stresses are (env, tet, 3, 3). Local forces (env, tet, 4, 3)
    follow tets order. Nodal forces retain all contributions; reactions oppose
    them only where the boolean fixed mask broadcasts true to (env, node).
    """
    gradient, _, _ = tet_gradients(reference, tets, current)
    if temperature.shape != current.shape[:2]:
        raise ValueError('expected temperature (env, node)')
    if reference_temperature.shape != (len(tets),) or alpha.shape != (len(tets),):
        raise ValueError('expected reference temperature and expansion coefficient (tet,)')
    if any(field.dtype != current.dtype for field in (temperature, reference_temperature, alpha)):
        raise TypeError('thermal inputs must match coordinate dtype')
    fixed = np.broadcast_to(fixed, temperature.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')

    centroid = temperature[:, tets].mean(axis=-1)
    expansion = alpha * (centroid - reference_temperature)
    thermal = expansion[..., None, None] * np.eye(3, dtype=current.dtype)
    elastic = fem_green_strain(gradient, True) - thermal
    second = fem_stvk_stress(elastic, lame_lambda, lame_mu, True)
    first = fem_first_piola(gradient, second, True)
    local = fem_element_force(reference, tets, first, True)
    nodal = np.zeros_like(current)
    np.add.at(nodal, (slice(None), tets), local)
    reaction = np.where(fixed[..., None], -nodal, 0)
    return FemThermalStrain(centroid, thermal, elastic, second, first, local, nodal, reaction)
