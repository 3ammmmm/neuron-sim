"""Conservative fixed-sweep backward Euler heat exchange on SPH neighbors."""

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm


def sph_implicit_heat(pos, mass, density, temperature, conductivity, heat_capacity,
                      smoothing_length, dt, valid, pair, pair_valid, fixed,
                      boundary_heat_rate, iterations):
    """Use the scalar SPH heat transport fields, with total capacity C in J/K.

    pos (E,N,3) sets precision. Particle fields are (E,N), dt scalar or (E,).
    Each enabled pair (E,P,2) contributes a symmetric conductance G (W/K).
    Invalid particles retain temperature and have zero derived quantities.

    Start with prescribed heat B = dt * boundary_heat_rate and no edge heat.
    Each sweep relaxes signed inward edge heat toward dt G (T_other - T),
    synchronously, then restores free T from T_old + (B + sum q) / C.
    This is capacity-preconditioned Richardson with a row-sum spectral bound.
    Fixed particles retain T_old; fixed_heat is positive for reservoir uptake.
    Enthalpy uses zero reference temperature and constant capacity (no latent heat).

    Even before convergence, sum(delta enthalpy + fixed_heat) = sum B.
    residual (E,N), in J, is the final free-row implicit heat demand minus
    C delta T, not an extra heat source. Only at convergence can the final
    constitutive flux replace the settled pair_heat (E,P,2) in the balance.
    """
    if (not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool)
            or iterations < 0):
        raise ValueError('expected nonnegative integer iterations')
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    dtype = pos.dtype
    fields = [np.asarray(value, dtype=dtype) for value in
              (mass, density, temperature, conductivity, heat_capacity, boundary_heat_rate)]
    mass, density, initial, conductivity, capacity, power = fields
    valid = np.asarray(valid, dtype=bool)
    fixed = np.asarray(fixed, dtype=bool)
    if any(value.shape != pos.shape[:2] for value in (*fields, valid, fixed)):
        raise ValueError('particle fields must match pos (env, particle)')
    radius = np.asarray(smoothing_length, dtype=dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    step = np.asarray(dt, dtype=dtype)
    if step.shape not in ((), (len(pos),)) or not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected finite nonnegative dt scalar or (env,)')
    step = np.broadcast_to(step, (len(pos),))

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
    active &= (mass > 0) & (density > 0) & (capacity > 0) & (conductivity >= 0)
    free = active & ~fixed
    conducting = active & (conductivity > 0)
    keep = conducting[env[:, None], ends].all(axis=1)
    env, slot, ends = env[keep], slot[keep], ends[keep]
    distance = norm(pos[env, ends[:, 0]] - pos[env, ends[:, 1]])
    inside = distance < radius
    env, slot, ends = env[inside], slot[inside], ends[inside]
    left, right = (env, ends[:, 0]), (env, ends[:, 1])
    mean = 2 * conductivity[left] * conductivity[right] / (conductivity[left] + conductivity[right])
    kernel = dtype.type(45 / np.pi) / radius**6 * (radius - distance[inside])
    conductance = np.zeros(enabled.shape, dtype)
    conductance[env, slot] = mean * (mass[left] / density[left]) * (mass[right] / density[right]) * kernel
    weight = step[env] * conductance[env, slot]
    degree = np.zeros_like(initial)
    np.add.at(degree, left, weight)
    np.add.at(degree, right, weight)
    degree[~free] = 0
    degree[free] /= capacity[free]
    alpha = 1 / (1 + 2 * degree.max(axis=1, initial=0))
    relax = np.where(fixed[left] & fixed[right], 1, alpha[env])

    source = step[:, None] * np.where(active, power, 0)
    updated = initial.copy()
    exchange = np.zeros_like(weight)
    for sweep in range(int(iterations) + 1):
        heat = source.copy()
        np.add.at(heat, left, exchange)
        np.add.at(heat, right, -exchange)
        updated[free] = initial[free]
        moving = free & (heat != 0)
        updated[moving] += heat[moving] / capacity[moving]
        target = weight * (updated[right] - updated[left])
        if sweep < iterations:
            exchange += relax * (target - exchange)

    pair_heat = np.zeros(pair.shape, dtype)
    pair_heat[env, slot, 0] = exchange
    pair_heat[env, slot, 1] = -exchange
    enthalpy = np.zeros_like(initial)
    enthalpy[active] = capacity[active] * initial[active]
    enthalpy[free] += heat[free]
    residual = source.copy()
    np.add.at(residual, left, target)
    np.add.at(residual, right, -target)
    residual[~free] = 0
    residual[free] -= capacity[free] * (updated[free] - initial[free])
    return dict(pair_conductance=conductance, pair_heat=pair_heat, temperature=updated,
                enthalpy=enthalpy, fixed_heat=np.where(fixed, heat, 0), residual=residual)
