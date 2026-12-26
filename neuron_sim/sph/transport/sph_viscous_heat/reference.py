"""Convert physical SPH viscosity work into particle internal energy."""

import numpy as np


def sph_viscous_heat(vel, pair_force, temperature, heat_capacity, dt, valid, pair, pair_valid):
    """Recover work at the velocities used to evaluate the physical forces.

    Use pair_force (E,P,2,3) from sph_viscosity or sph_variable_viscosity,
    not the already recovered artificial forces from sph_compression_loss.
    vel (E,N,3) sets precision. For opposite forces, mechanical power is
    F_i·v_i + F_j·v_j = F_i·(v_i-v_j). Return its negative as pair_power
    (E,P) in W, including for shear and separation. dt is scalar or (E,).

    Split dt * pair_power into pair_heat (E,P,2) in J proportional to total
    heat_capacity (E,N) in J/K, giving equal temperature increments per pair.
    Sum all slots into internal_energy_change (E,N) in J before updating
    temperature (E,N). This is explicit work, not a finite kinetic-energy
    difference. Disabled slots may contain padding; repeated slots count.
    Inactive particles, invalid capacities and nonfinite states or forces
    suppress incident work and leave unheated temperatures unchanged.
    """
    vel = np.asarray(vel)
    if vel.ndim != 3 or vel.shape[-1] != 3 or vel.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 vel (env, particle, 3)')
    dtype = vel.dtype
    temperature = np.asarray(temperature, dtype=dtype)
    capacity = np.asarray(heat_capacity, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    if not temperature.shape == capacity.shape == valid.shape == vel.shape[:2]:
        raise ValueError('expected particle fields (env, particle)')
    step = np.asarray(dt, dtype=dtype)
    if step.shape not in ((), (len(vel),)) or not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected nonnegative finite dt scalar or (env,)')
    step = np.broadcast_to(step, (len(vel),))

    pair = np.asarray(pair)
    enabled = np.asarray(pair_valid, dtype=bool)
    forces = np.asarray(pair_force, dtype=dtype)
    if (enabled.ndim != 2 or len(enabled) != len(vel) or pair.shape != (*enabled.shape, 2)
            or pair.dtype.kind not in 'iu' or forces.shape != (*pair.shape, 3)):
        raise ValueError('expected integer pair (E,P,2), pair_valid (E,P) and pair_force (E,P,2,3)')
    env, slot = np.nonzero(enabled)
    ends = pair[env, slot]
    if np.any(ends < 0) or np.any(ends >= vel.shape[1]) or np.any(ends[:, 0] == ends[:, 1]):
        raise ValueError('enabled pairs require distinct local particle IDs')

    active = valid & np.isfinite(vel).all(axis=-1) & np.isfinite(temperature)
    active &= np.isfinite(capacity) & (capacity > 0)
    keep = active[env[:, None], ends].all(axis=1) & np.isfinite(forces[env, slot]).all(axis=(1, 2))
    env, slot, ends = env[keep], slot[keep], ends[keep]
    first, second = forces[env, slot].transpose(1, 0, 2)
    if np.any(first != -second):
        raise ValueError('viscous endpoint forces must be opposite')
    relative = vel[env, ends[:, 1]] - vel[env, ends[:, 0]]
    power = np.sum(first * relative, axis=-1)
    if np.any(power < 0):
        raise ValueError('physical viscosity cannot supply mechanical power')

    index = (env[:, None], ends)
    capacities = capacity[index]
    fractions = capacities / capacities.sum(axis=1, keepdims=True)
    pair_power = np.zeros(enabled.shape, dtype=dtype)
    pair_power[env, slot] = power
    pair_heat = np.zeros(pair.shape, dtype=dtype)
    pair_heat[env, slot] = (step[env] * power)[:, None] * fractions
    energy = np.zeros_like(temperature)
    np.add.at(energy, index, pair_heat[env, slot])
    updated = temperature.copy()
    heated = energy != 0
    updated[heated] += energy[heated] / capacity[heated]
    return dict(pair_power=pair_power, pair_heat=pair_heat, internal_energy_change=energy, temperature=updated)
