"""Limit internal kinetic energy after MPM grid-to-particle transfer."""

from typing import NamedTuple

import numpy as np


class ReturnEnergyLimit(NamedTuple):
    velocity: np.ndarray
    center_velocity: np.ndarray
    internal_before: np.ndarray
    internal_after: np.ndarray
    energy_before: np.ndarray
    energy_after: np.ndarray
    removed_energy: np.ndarray
    scale: np.ndarray
    limited: np.ndarray


def mpm_return_energy_limit(velocity, mass, material, updated, budget) -> ReturnEnergyLimit:
    """Project returned velocities onto a per-(environment, material) energy budget.

    Pass Transfer.velocity (env, particle, xyz) and Transfer.updated, or the
    corresponding candidate and response mask. Mass, material and updated use
    (env, particle). False records and zero masses keep the supplied velocity
    and contribute nothing. Feed the resulting velocity into the next frame.

    Diagnostics use budget.shape, with xyz appended for center_velocity.
    Energy includes translation; removed_energy is the loss of internal energy.
    Empty groups have zero center and energies. Empty, singleton and translating
    groups have unit scale and limited=False, even at zero budget.

    An environment with a responding velocity that is not finite (a diverged
    grid gathers NaN or Inf) is left out whole: its particles keep the
    supplied velocity and its groups have unit scale and zero energies, so the
    other environments are limited as without it.
    """
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype or budget.dtype != dtype:
        raise TypeError('expected shared float32 or float64 precision')
    if material.dtype.kind not in 'iu' or updated.dtype != np.bool_:
        raise TypeError('expected integer material and boolean updated')
    if (mass.ndim != 2 or velocity.shape != (*mass.shape, 3) or material.shape != mass.shape
            or updated.shape != mass.shape or budget.ndim != 2 or len(budget) != len(mass)):
        raise ValueError('inconsistent particle or group shapes')
    if not np.all(np.isfinite(budget) & (budget >= 0)):
        raise ValueError('expected finite nonnegative budgets')
    if not np.all(np.isfinite(mass[updated]) & (mass[updated] >= 0)):
        raise ValueError('expected finite nonnegative responding masses')

    responding = updated & (mass > 0)
    phase = material[responding]
    if np.any(phase < 0) or np.any(phase >= budget.shape[1]):
        raise IndexError('responding material outside budget table')
    diverged = (responding & ~np.isfinite(velocity).all(axis=-1)).any(axis=1)
    env, particle = np.nonzero(responding & ~diverged[:, None])
    phase = material[env, particle]
    group = env, phase
    amount = mass[env, particle]
    candidate = velocity[env, particle]

    def reduce_group(values):
        result = np.zeros((*budget.shape, *values.shape[1:]), dtype=dtype)
        np.add.at(result, group, values)
        return result

    def energy(values):
        return reduce_group(0.5 * amount * np.sum(values * values, axis=-1))

    total = reduce_group(amount)
    anchor = np.full(budget.shape, mass.shape[1], dtype=np.intp)
    np.minimum.at(anchor, group, particle)
    occupied = np.nonzero(total > 0)

    def decompose(values):
        center = np.zeros((*budget.shape, 3), dtype=dtype)
        center[occupied] = values[occupied[0], anchor[occupied]]
        offset = values[env, particle] - center[group]
        mean_offset = reduce_group(amount[:, None] * offset)
        mean_offset[occupied] /= total[occupied][:, None]
        return center + mean_offset, offset - mean_offset[group]

    center, relative = decompose(velocity)
    before = energy(relative)
    limited = before > budget
    scale = np.ones_like(budget)
    scale[limited] = np.sqrt(budget[limited] / before[limited])

    change = limited[group]
    output = velocity.copy()
    selected = env[change], phase[change]
    output[env[change], particle[change]] = center[selected] + scale[selected][:, None] * relative[change]
    _, remaining = decompose(output)
    after = energy(remaining)
    return ReturnEnergyLimit(output, center, before, after, energy(candidate), energy(output[env, particle]),
                             before - after, scale, limited)
