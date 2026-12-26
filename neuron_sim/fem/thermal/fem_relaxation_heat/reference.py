"""Step-and-hold Maxwell relaxation and its lumped thermal source."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.core.fem_green_strain.reference import fem_green_strain
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


class FemRelaxationHeat(NamedTuple):
    volume: np.ndarray
    active: np.ndarray
    strain: np.ndarray
    history: np.ndarray
    equilibrium_energy: np.ndarray
    equilibrium_change: np.ndarray
    branch_energy: np.ndarray
    branch_change: np.ndarray
    branch_work: np.ndarray
    external_work: np.ndarray
    dissipation: np.ndarray
    branch_heat: np.ndarray
    nodal_heat: np.ndarray
    nodal_capacity: np.ndarray
    fixed_heat: np.ndarray
    temperature: np.ndarray


def _energy(strain, lame_lambda, lame_mu, volume):
    trace = np.trace(strain, axis1=-2, axis2=-1)
    norm2 = np.sum(strain * strain, axis=(-2, -1))
    return volume * (0.5 * lame_lambda * trace**2 + lame_mu * norm2)


def fem_relaxation_heat(
    reference, tets, current, previous_strain, history, lame_lambda, lame_mu,
    branch_lambda, branch_mu, tau, temperature, heat_capacity, dt, *,
    heat_fraction=1, fixed=False, valid=True, reset=False,
) -> FemRelaxationHeat:
    """Apply a strain jump at frozen history, then hold strain for scalar dt >= 0.

    Feed back strain (env, tet, 3, 3), history (env, tet, branch, 3, 3)
    and temperature (env, node). Start the two symmetric tensor states at
    zero. Reset (env,) clears both before loading, not the input temperature.
    Invalid, inverted or nonfinite current elements freeze post-reset state
    and contribute neither energy nor capacity.

    Equilibrium moduli are (tet,); branch moduli and positive tau are
    (tet, branch). Energy fields include reference volume, not rates.
    Branch work is the jump in spring energy before relaxation. Dissipation
    is the loss during the hold; heat_fraction in [0, 1] broadcasts to
    (tet, branch). Volumetric heat capacity broadcasts to (env, tet).
    Fixed nodes keep their temperature; fixed_heat is signed into the body.
    This is a source step only, without conduction or thermal expansion.
    """
    finite = np.isfinite(current)
    gradient, volume, determinant = tet_gradients(reference, tets, np.where(finite, current, 0))
    dtype = current.dtype
    if previous_strain.shape != gradient.shape or temperature.shape != current.shape[:2]:
        raise ValueError('expected previous_strain (env, tet, 3, 3) and temperature (env, node)')
    if tau.ndim != 2 or tau.shape[0] != len(tets) or history.shape != (len(current), *tau.shape, 3, 3):
        raise ValueError('expected tau (tet, branch) and history (env, tet, branch, 3, 3)')
    if lame_lambda.shape != volume.shape or lame_mu.shape != volume.shape:
        raise ValueError('expected equilibrium moduli (tet,)')
    if branch_lambda.shape != tau.shape or branch_mu.shape != tau.shape:
        raise ValueError('expected branch moduli (tet, branch)')
    material = (lame_lambda, lame_mu, branch_lambda, branch_mu, tau)
    if any(field.dtype != dtype for field in (*material, previous_strain, history, temperature)):
        raise TypeError('material and state must match coordinate dtype')
    if any(not np.all(np.isfinite(field) & (field >= 0)) for field in material) or np.any(tau == 0):
        raise ValueError('expected finite nonnegative moduli and finite positive tau')
    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar dt')
    fraction = np.broadcast_to(np.asarray(heat_fraction, dtype=dtype), tau.shape)
    capacity = np.broadcast_to(np.asarray(heat_capacity, dtype=dtype), determinant.shape)
    if not np.all((fraction >= 0) & (fraction <= 1)):
        raise ValueError('expected heat_fraction in [0, 1]')
    if not np.all(np.isfinite(capacity) & (capacity > 0)) or not np.isfinite(temperature).all():
        raise ValueError('expected finite temperature and finite positive heat capacity')
    valid = np.broadcast_to(valid, determinant.shape)
    reset = np.broadcast_to(reset, (len(current),))
    fixed = np.broadcast_to(fixed, temperature.shape)
    if any(mask.dtype != np.bool_ for mask in (valid, reset, fixed)):
        raise TypeError('expected boolean masks')

    active = valid & finite.all(axis=-1)[:, tets].all(axis=-1) & np.isfinite(determinant) & (determinant > 0)
    strain = fem_green_strain(gradient, active)
    mask = active[..., None, None]
    previous_strain = np.where(reset[:, None, None, None], 0, previous_strain)
    history = np.where(reset[:, None, None, None, None], 0, history)
    old_strain = np.where(mask, previous_strain, 0)
    old_history = np.where(mask[..., None], history, 0)
    if not np.isfinite(old_strain).all() or not np.isfinite(old_history).all():
        raise ValueError('nonfinite active mechanical state')

    equilibrium = _energy(strain, lame_lambda, lame_mu, volume)
    equilibrium_change = equilibrium - _energy(old_strain, lame_lambda, lame_mu, volume)
    springs = (branch_lambda, branch_mu, volume[:, None])
    before = _energy(old_strain[:, :, None] - old_history, *springs)
    loaded = _energy(strain[:, :, None] - old_history, *springs)
    branch_work = loaded - before
    external_work = equilibrium_change + branch_work.sum(axis=-1)
    with np.errstate(over='ignore', under='ignore'):
        exponent = -dt / tau
        decay = np.exp(exponent)[..., None, None]
        gain = -np.expm1(exponent)[..., None, None]
        branch_energy = loaded * np.exp(2 * exponent)
        dissipation = loaded * -np.expm1(2 * exponent)
    updated = decay * old_history + gain * strain[:, :, None]
    branch_heat = fraction * dissipation
    nodal_heat = np.zeros_like(temperature)
    nodal_capacity = np.zeros_like(temperature)
    nodes = (slice(None), tets)
    np.add.at(nodal_heat, nodes, branch_heat.sum(axis=-1, keepdims=True) / 4)
    np.add.at(nodal_capacity, nodes, (active * capacity * volume / 4)[..., None])
    fixed_heat = np.where(fixed, -nodal_heat, 0)
    free = ~fixed & (nodal_capacity > 0) & (nodal_heat > 0)
    next_temperature = temperature.copy()
    next_temperature[free] += nodal_heat[free] / nodal_capacity[free]
    return FemRelaxationHeat(
        volume, active, np.where(mask, strain, previous_strain), np.where(mask[..., None], updated, history),
        equilibrium, equilibrium_change, branch_energy, branch_energy - before, branch_work, external_work,
        dissipation, branch_heat, nodal_heat, nodal_capacity, fixed_heat, next_temperature,
    )
