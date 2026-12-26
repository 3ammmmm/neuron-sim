"""Conservative heat conduction on three-dimensional SPH neighbor slots."""

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm


def sph_heat_transport(pos, mass, density, temperature, conductivity, heat_capacity, smoothing_length,
                       dt, valid, pair, pair_valid, fixed, boundary_heat_rate):
    """Advance from old temperatures, using pos (E,N,3) precision throughout.

    Particle fields are (E,N). heat_capacity is total J/K, not specific heat.
    pair_heat_rate (E,P,2) is positive inward (W). Conductance is the harmonic
    mean conductivity times both volumes and 45 max(h-r,0)/(pi h^6).
    heat_rate includes prescribed boundary_heat_rate (W, positive inward).
    Fixed particles conduct at their input temperature; fixed_heat (J) is
    positive for energy absorbed by their reservoirs, negative for supply.
    Other particles advance by dt * heat_rate / heat_capacity. For monotone
    conduction choose dt * sum(conductances) <= heat_capacity per particle.

    Disabled or nonfinite particles, nonpositive masses, densities or capacities
    and negative conductivities are inactive. Zero conductivity only blocks
    conduction. Each enabled slot counts once; disabled IDs may be padding.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    dtype = pos.dtype
    fields = [np.asarray(field, dtype=dtype) for field in
              (mass, density, temperature, conductivity, heat_capacity, boundary_heat_rate)]
    mass, density, temperature, conductivity, heat_capacity, boundary_heat_rate = fields
    valid = np.asarray(valid, dtype=bool)
    fixed = np.asarray(fixed, dtype=bool)
    if any(field.shape != pos.shape[:2] for field in (*fields, valid, fixed)):
        raise ValueError('particle fields must match pos (env, particle)')
    radius = np.asarray(smoothing_length, dtype=dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    step = np.asarray(dt, dtype=dtype)
    if step.shape not in ((), (len(pos),)) or not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected nonnegative finite dt scalar or (env,)')
    step = np.broadcast_to(step, (len(pos),))[:, None]

    pair = np.asarray(pair)
    enabled = np.asarray(pair_valid, dtype=bool)
    if (enabled.ndim != 2 or len(enabled) != len(pos) or pair.shape != (*enabled.shape, 2)
            or pair.dtype.kind not in 'iu'):
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    env, slot = np.nonzero(enabled)
    ends = pair[env, slot]
    if np.any(ends < 0) or np.any(ends >= pos.shape[1]) or np.any(ends[:, 0] == ends[:, 1]):
        raise ValueError('enabled pairs require distinct local particle IDs')

    active = valid & np.isfinite(pos).all(axis=-1)
    for field in fields:
        active &= np.isfinite(field)
    active &= (mass > 0) & (density > 0) & (heat_capacity > 0) & (conductivity >= 0)
    conducting = active & (conductivity > 0)
    keep = conducting[env[:, None], ends].all(axis=1)
    env, slot, ends = env[keep], slot[keep], ends[keep]
    distance = norm(pos[env, ends[:, 0]] - pos[env, ends[:, 1]])
    inside = distance < radius
    env, slot, ends = env[inside], slot[inside], ends[inside]
    left, right = (env, ends[:, 0]), (env, ends[:, 1])
    volume = np.zeros_like(mass)
    np.divide(mass, density, out=volume, where=conducting)
    mean = 2 * conductivity[left] * conductivity[right] / (conductivity[left] + conductivity[right])
    kernel = (dtype.type(45 / np.pi) / radius**6) * (radius - distance[inside])
    flux = mean * (volume[left] * volume[right]) * kernel * (temperature[right] - temperature[left])
    pair_heat_rate = np.zeros(pair.shape, dtype=dtype)
    pair_heat_rate[env, slot, 0] = flux
    pair_heat_rate[env, slot, 1] = -flux
    heat_rate = np.zeros_like(temperature)
    np.add.at(heat_rate, (env[:, None], ends), pair_heat_rate[env, slot])
    np.add(heat_rate, boundary_heat_rate, out=heat_rate, where=active)
    energy = step * heat_rate
    moving = active & ~fixed & (energy != 0)
    updated = temperature.copy()
    updated[moving] += energy[moving] / heat_capacity[moving]
    return dict(pair_heat_rate=pair_heat_rate, heat_rate=heat_rate, temperature=updated,
                fixed_heat=np.where(fixed, energy, 0))
