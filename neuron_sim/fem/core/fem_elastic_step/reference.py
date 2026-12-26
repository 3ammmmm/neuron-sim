"""One batched tetrahedral StVK step with material damping and body loads."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.material.fem_first_piola import fem_first_piola
from neuron_sim.fem.core.fem_green_strain.reference import fem_green_strain
from neuron_sim.fem.core.fem_mass_load.reference import FemMassLoad, fem_mass_load
from neuron_sim.fem.core.fem_nodal_step.reference import FemNodalStep, fem_nodal_step
from neuron_sim.fem.material.fem_stvk_stress.reference import fem_stvk_stress
from neuron_sim.fem.material.fem_viscous_force.reference import FemViscousForce, fem_viscous_force


class FemElasticStep(NamedTuple):
    strain: np.ndarray
    second_piola: np.ndarray
    first_piola: np.ndarray
    elastic_force: np.ndarray
    viscous: FemViscousForce
    mass_load: FemMassLoad
    nodal: FemNodalStep
    reaction: np.ndarray


def fem_elastic_step(
    reference, tets, position, velocity, lame_lambda, lame_mu, bulk, shear, density, acceleration, valid, fixed, dt,
) -> FemElasticStep:
    """Advance (env, node, 3) states using forces evaluated at step entry.

    The four material arrays are (tet,). Both branches use viscous.gradient;
    top-level stresses and local forces are elastic only. All reference tets
    must be nonsingular, even if masked; current collapse/inversion is valid.
    Reaction balances the full nodal load on fixed nodes, whose states persist.
    """
    if acceleration.shape != position.shape:
        raise ValueError('expected acceleration matching position (env, node, 3)')
    viscous = fem_viscous_force(reference, tets, position, velocity, bulk, shear, valid)
    strain = fem_green_strain(viscous.gradient, valid)
    second = fem_stvk_stress(strain, lame_lambda, lame_mu, valid)
    first = fem_first_piola(viscous.gradient, second, valid)
    elastic_force = fem_element_force(reference, tets, first, valid)
    mass_load = fem_mass_load(reference, tets, density, acceleration, valid, fixed)
    nodal = fem_nodal_step(
        tets, elastic_force + viscous.element_force, valid, mass_load.nodal_load, mass_load.inv_mass,
        fixed, position, velocity, dt,
    )
    reaction = np.where(np.asarray(fixed)[..., None], -nodal.total_force, 0)
    return FemElasticStep(strain, second, first, elastic_force, viscous, mass_load, nodal, reaction)
