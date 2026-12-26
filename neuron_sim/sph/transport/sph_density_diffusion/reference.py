"""Explicit three-dimensional SPH density diffusion on undirected neighbor slots."""

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm


def sph_density_diffusion(pos, mass, density, smoothing_length, diffusivity, dt, valid, pair, pair_valid):
    """Return pair_exchange (E,P,2), exchange, density_rate and new density (E,N).

    For old volumes V_i = m_i/rho_i, L = 45 max(h-r,0)/(pi h^6), the exchange
    into i is Q = D V_i V_j L (rho_j-rho_i) in mass/time; j receives -Q.
    L has a finite peak at r=0. Sum Q before dividing by V_i and advancing
    rho_i by dt * density_rate. Recompute volumes on each call. For a convex
    update callers must keep dt D sum_j(V_j L_ij) <= 1 at every particle
    each step, with representable intermediates. No timestep clipping.

    pos (E,N,3) sets precision. mass, density and valid are (E,N); disabled
    or nonfinite states and nonpositive mass/density do not interact. h and
    D are shared scalars, dt scalar or (E,). Each enabled pair (E,P,2) names
    distinct local IDs; repeats count separately. Masked slots may be padding.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    dtype = pos.dtype
    mass = np.asarray(mass, dtype=dtype)
    density = np.asarray(density, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    if not mass.shape == density.shape == valid.shape == pos.shape[:2]:
        raise ValueError('particle fields must match pos')
    radius = np.asarray(smoothing_length, dtype=dtype)
    coefficient = np.asarray(diffusivity, dtype=dtype)
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(pos),))
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if coefficient.ndim or not np.isfinite(coefficient) or coefficient < 0:
        raise ValueError('expected nonnegative finite diffusivity')
    if not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected nonnegative finite dt')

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
    active &= np.isfinite(mass) & (mass > 0) & np.isfinite(density) & (density > 0)
    keep = active[env[:, None], ends].all(axis=1)
    env, slot, ends = env[keep], slot[keep], ends[keep]
    distance = norm(pos[env, ends[:, 0]] - pos[env, ends[:, 1]])
    inside = distance < radius
    env, slot, ends = env[inside], slot[inside], ends[inside]
    left, right = (env, ends[:, 0]), (env, ends[:, 1])
    volume = np.zeros_like(density)
    np.divide(mass, density, out=volume, where=active)
    laplacian = (dtype.type(45 / np.pi) / radius**6) * (radius - distance[inside])
    flux = coefficient * (volume[left] * volume[right]) * laplacian * (density[right] - density[left])
    pair_exchange = np.zeros(pair.shape, dtype=dtype)
    pair_exchange[env, slot, 0] = flux
    pair_exchange[env, slot, 1] = -flux
    exchange = np.zeros_like(density)
    np.add.at(exchange, (env[:, None], ends), pair_exchange[env, slot])
    rate = np.zeros_like(density)
    np.divide(exchange, volume, out=rate, where=active)
    updated = density.copy()
    moving = np.nonzero((rate != 0) & (step[:, None] != 0))
    updated[moving] += step[moving[0]] * rate[moving]
    return dict(pair_exchange=pair_exchange, exchange=exchange, density_rate=rate, density=updated)
