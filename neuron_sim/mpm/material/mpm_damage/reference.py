"""Irreversible tensile damage for Saint Venant–Kirchhoff MPM particles."""

from typing import NamedTuple

import numpy as np


class DamageResult(NamedTuple):
    drive: np.ndarray
    history: np.ndarray
    damage: np.ndarray
    dissipation: np.ndarray
    piola: np.ndarray
    tau: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray


def mpm_damage(deformation_gradient, history, reference_volume, lame_lambda, shear_modulus,
               onset, failure, node_index, weight_gradient, particle_valid, neighbor_valid, nnode) -> DamageResult:
    """Advance peak tensile energy density H and scatter effective internal forces.

    For Green strain E, W± = lambda/2 <tr E>±² + mu sum <e_i>±² with
    principal strains e_i. H' = max(H, W+); d(H) ramps linearly from 0 to 1
    between onset and failure (Pa). At fixed updated damage, differentiate
    (1-d) W+ + W- to obtain P and tau = P F.T. Dissipation is the energy
    lost at fixed current F, V0 W+ (d(H') - d(H)), in joules per step.

    F is (env, particle, 3, 3); H (initially zero, the only carried state),
    V0 and fixed material parameters broadcast to particle_valid.shape.
    Indices and masks append slots, spatial gradients append xyz as well.
    Each slot adds -V0 tau grad_x N to its local (env, nnode, 3) grid.
    Real outputs use F's precision. Disabled or invalid particles keep H
    and emit zero diagnostics and forces. Missing slots do not stop damage.
    """
    dtype = deformation_gradient.dtype

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), particle_valid.shape)

    peak, volume, lam, mu, lower, upper = map(field, (history, reference_volume, lame_lambda,
                                                     shear_modulus, onset, failure))
    gradients = np.asarray(weight_gradient, dtype=dtype)
    valid = (particle_valid & np.isfinite(peak) & (peak >= 0) & np.isfinite(volume) & (volume > 0)
             & np.isfinite(lam) & (lam >= 0) & np.isfinite(mu) & (mu >= 0)
             & (lower >= 0) & (upper > lower) & np.isfinite(upper)
             & np.all(~neighbor_valid | np.isfinite(gradients).all(axis=-1), axis=-1))
    identity = np.eye(3, dtype=dtype)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        enabled = deformation_gradient[valid]
        ratio = (enabled[:, 0] * np.cross(enabled[:, 1], enabled[:, 2])).sum(axis=-1)
        strain = (enabled.swapaxes(-1, -2) @ enabled - identity) * 0.5
        usable = np.isfinite(ratio) & (ratio > 0) & np.isfinite(strain).all(axis=(-2, -1))
        valid[valid] = usable
        deformation = enabled[usable]
        principal, axes = np.linalg.eigh(strain[usable])
        positive = np.maximum(principal, 0)
        trace = principal.sum(axis=-1)
        tensile = 0.5 * lam[valid] * np.maximum(trace, 0)**2 + mu[valid] * (positive**2).sum(axis=-1)
        updated = np.maximum(peak[valid], tensile)

        def soften(energy):
            return np.clip((energy - lower[valid]) / (upper[valid] - lower[valid]), 0, 1)

        fraction = soften(updated)
        loss = volume[valid] * tensile * (fraction - soften(peak[valid]))
        bulk = lam[valid] * (trace - fraction * np.maximum(trace, 0))
        stress = bulk[:, None] + 2 * mu[valid, None] * (principal - fraction[:, None] * positive)
        second = (axes * stress[:, None, :]) @ axes.swapaxes(-1, -2)
        first = deformation @ second
        spatial = first @ deformation.swapaxes(-1, -2)
    finite = (np.isfinite(tensile) & np.isfinite(loss) & np.isfinite(first).all(axis=(-2, -1))
              & np.isfinite(spatial).all(axis=(-2, -1)))
    valid[valid] = finite
    drive, damage, dissipation = (np.zeros_like(peak) for _ in range(3))
    new_history = peak.copy()
    drive[valid], new_history[valid] = tensile[finite], updated[finite]
    damage[valid], dissipation[valid] = fraction[finite], loss[finite]
    piola = np.zeros_like(deformation_gradient)
    tau = np.zeros_like(deformation_gradient)
    piola[valid], tau[valid] = first[finite], spatial[finite]

    active = valid[..., None] & neighbor_valid & np.any(gradients != 0, axis=-1)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= nnode):
        raise IndexError('active node index outside grid')
    force = np.zeros_like(gradients)
    force[active] = -volume[env, particle, None] * (tau[env, particle] @ gradients[active, :, None])[..., 0]
    grid = np.zeros((len(valid), nnode, 3), dtype=dtype)
    np.add.at(grid, (env, node), force[active])
    return DamageResult(drive, new_history, damage, dissipation, piola, tau, force, grid, valid)
