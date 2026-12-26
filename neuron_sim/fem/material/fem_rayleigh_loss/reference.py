"""Rayleigh damping on a reference mesh of linear tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


class FemRayleighLoss(NamedTuple):
    mass_force: np.ndarray
    stiffness_force: np.ndarray
    nodal_force: np.ndarray
    reaction: np.ndarray
    nodal_power: np.ndarray
    power: np.ndarray


def fem_rayleigh_loss(
    reference, tets, velocity, density, lame_lambda, lame_mu, alpha, beta, valid=True, fixed=False,
) -> FemRayleighLoss:
    """Apply -(alpha M + beta K0) v, weighting each tet before assembly.

    Material, regional alpha/beta and valid broadcast to (env, tet); fixed
    broadcasts to (env, node). M lumps rho V/4 at each corner. K0 uses the
    symmetric reference velocity gradient and isotropic small-strain law.
    All reference tetrahedra must be nonsingular, including masked ones.

    Forces match velocity (env, node, 3). Fixed nodes retain their prescribed
    velocity and damping force; reaction balances that force only there.
    Nodal loss -v dot f can be signed; its sum per environment is dissipated
    power, excluding work by the supports.
    """
    if velocity.ndim != 3 or velocity.shape[1:] != reference.shape:
        raise ValueError('expected velocity (env, node, 3) matching reference')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices (tet, 4)')
    valid = np.broadcast_to(valid, (len(velocity), len(tets)))
    fixed = np.broadcast_to(fixed, velocity.shape[:2])
    if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean valid and fixed masks')

    def parameter(values):
        values = np.broadcast_to(np.asarray(values, dtype=velocity.dtype), valid.shape)
        values = np.where(valid, values, 0)
        if not np.all(np.isfinite(values)):
            raise ValueError('expected finite active material and damping parameters')
        return values

    rho, lam, mu, alpha, beta = map(parameter, (density, lame_lambda, lame_mu, alpha, beta))
    if np.any((rho < 0) | (alpha < 0) | (beta < 0)):
        raise ValueError('expected nonnegative density and damping coefficients')
    if np.any((mu < 0) | (3 * lam + 2 * mu < 0)):
        raise ValueError('expected nonnegative shear and bulk moduli')

    env, elem = np.nonzero(valid)
    nodes = (env[:, None], tets[elem])
    active = np.zeros_like(fixed)
    active[nodes] = True
    speed = np.where(active[..., None], velocity, 0)
    gradient, volume, _ = tet_gradients(reference, tets, speed)
    mass = np.zeros_like(speed[..., 0])
    np.add.at(mass, nodes, (alpha * rho * volume / 4)[env, elem, None])
    mass_force = -mass[..., None] * speed

    stress = mu[..., None, None] * (gradient + gradient.swapaxes(-1, -2))
    axes = np.arange(3)
    stress[..., axes, axes] += (lam * np.trace(gradient, axis1=-2, axis2=-1))[..., None]
    local = fem_element_force(reference, tets, beta[..., None, None] * stress, valid)
    stiffness_force = np.zeros_like(speed)
    np.add.at(stiffness_force, nodes, local[env, elem])

    nodal_force = mass_force + stiffness_force
    reaction = np.where(fixed[..., None], -nodal_force, 0)
    nodal_power = -np.sum(speed * nodal_force, axis=-1)
    return FemRayleighLoss(mass_force, stiffness_force, nodal_force, reaction, nodal_power, nodal_power.sum(axis=1))
