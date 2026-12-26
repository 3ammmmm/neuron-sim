"""Small-strain J2 plasticity with linear isotropic hardening on tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


class FemPlasticity(NamedTuple):
    strain: np.ndarray
    trial_stress: np.ndarray
    trial_equivalent: np.ndarray
    yielded: np.ndarray
    plastic_increment: np.ndarray
    stress: np.ndarray
    plastic_strain: np.ndarray
    equivalent_plastic_strain: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray


def fem_plasticity(
    reference, tets, displacement, bulk, shear, yield_stress, hardening,
    plastic_strain, equivalent_plastic_strain, valid=True,
) -> FemPlasticity:
    """Return one material update without modifying the incoming history.

    Displacement (env, node, 3) is total relative to reference (node, 3).
    Moduli, initial yield stress and hardening slope are (tet,). Supply
    symmetric deviatoric plastic strain (env, tet, 3, 3) and accumulated
    equivalent strain (env, tet); all floats share a float32/64 dtype.
    Plastic increment is the scalar increment of equivalent strain.
    False slots of valid (broadcast to env, tet) retain history and give
    zero response. All reference tetrahedra must have finite nonzero volume.
    """
    if displacement.ndim != 3 or displacement.shape[1:] != reference.shape:
        raise ValueError('expected displacement (env, node, 3)')
    shape = (len(displacement), len(tets))
    if plastic_strain.shape != (*shape, 3, 3) or equivalent_plastic_strain.shape != shape:
        raise ValueError('expected history (env, tet, 3, 3) and (env, tet)')
    materials = (bulk, shear, yield_stress, hardening)
    if any(field.shape != (len(tets),) for field in materials):
        raise ValueError('expected one material value per tetrahedron')
    if any(field.dtype != reference.dtype for field in (*materials, plastic_strain, equivalent_plastic_strain)):
        raise TypeError('material and history must match reference dtype')
    valid = np.broadcast_to(valid, shape)
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean validity')

    env, elem = np.nonzero(valid)
    if not valid.all():
        active = np.zeros(displacement.shape[:2], dtype=bool)
        active[env[:, None], tets[elem]] = True
        displacement = np.where(active[..., None], displacement, 0)
    gradient, _, _ = tet_gradients(reference, tets, displacement)
    gradient[~valid] = 0
    strain = (gradient + gradient.swapaxes(-1, -2)) * 0.5

    modulus, rigidity, initial, slope = (field[elem] for field in materials)
    history = equivalent_plastic_strain[valid]
    parameters = np.stack((modulus, rigidity, initial, slope, history))
    if not np.isfinite(parameters).all() or np.any(parameters < 0) or np.any(rigidity == 0):
        raise ValueError('expected finite nonnegative parameters and history, with positive shear modulus')
    active_strain = strain[valid]
    trace = np.trace(active_strain, axis1=-2, axis2=-1)
    identity = np.eye(3, dtype=reference.dtype)
    deviator = active_strain - (trace / 3)[:, None, None] * identity - plastic_strain[valid]
    trial_dev = (2 * rigidity)[:, None, None] * deviator
    trial = np.zeros_like(strain)
    trial[valid] = trial_dev + (modulus * trace)[:, None, None] * identity
    equivalent = np.zeros(shape, dtype=reference.dtype)
    equivalent[valid] = np.sqrt(1.5 * np.sum(trial_dev**2, axis=(-2, -1)))
    excess = equivalent[valid] - (initial + slope * history)
    flowing = excess > 0
    yielded = np.zeros(shape, dtype=bool)
    yielded[valid] = flowing

    increment = np.zeros_like(equivalent)
    increment[yielded] = excess[flowing] / (3 * rigidity[flowing] + slope[flowing])
    scale = 1.5 * increment[yielded] / equivalent[yielded]
    correction = scale[:, None, None] * trial_dev[flowing]
    updated = plastic_strain.copy()
    updated[yielded] += correction
    accumulated = equivalent_plastic_strain.copy()
    accumulated[yielded] += increment[yielded]
    stress = trial.copy()
    stress[yielded] -= (2 * rigidity[flowing])[:, None, None] * correction

    local = fem_element_force(reference, tets, stress, valid)
    nodal = np.zeros_like(displacement)
    np.add.at(nodal, (slice(None), tets), local)
    return FemPlasticity(strain, trial, equivalent, yielded, increment, stress, updated, accumulated, local, nodal)
