"""XSPH transport using supplied undirected neighbor slots."""

import numpy as np


def sph_transport_velocity(pos, vel, mass, density, smoothing_length, epsilon, dt, valid, fixed, pair, pair_valid):
    """Return Poly6 weight, pair_correction, correction, transport_vel, pos and physical vel.

    For each enabled slot (E,P,2), add epsilon W_ij m_j (v_j-v_i) / mean(rho_i,rho_j)
    to endpoint i and the reverse contribution to j. Repeated slots count separately.
    pair_correction (E,P,2,3) follows slot order. Fixed particles supply prescribed
    velocities but receive no correction or position update. Disabled particles and
    those with invalid state, mass or density remain unchanged and do not contribute.
    Particle vectors are (E,N,3), scalars and masks (E,N); dt is scalar or (E,).
    Only transport_vel advances positions. All results use pos precision.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    dtype = pos.dtype
    vel = np.asarray(vel, dtype=dtype)
    mass = np.asarray(mass, dtype=dtype)
    density = np.asarray(density, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    fixed = np.asarray(fixed, dtype=bool)
    if vel.shape != pos.shape or not mass.shape == density.shape == valid.shape == fixed.shape == pos.shape[:2]:
        raise ValueError('particle fields must match pos')
    radius = np.asarray(smoothing_length, dtype=dtype)
    epsilon = np.asarray(epsilon, dtype=dtype)
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(pos),))
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if epsilon.ndim or not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError('expected nonnegative finite epsilon')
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

    active = valid & np.isfinite(mass) & (mass > 0) & np.isfinite(density) & (density > 0)
    active &= np.isfinite(pos).all(axis=-1) & np.isfinite(vel).all(axis=-1)
    mobile = active & ~fixed
    keep = active[env[:, None], ends].all(axis=1)
    env, slot, ends = env[keep], slot[keep], ends[keep]
    delta = pos[env, ends[:, 0]] - pos[env, ends[:, 1]]
    distance2 = np.sum(delta * delta, axis=1)
    radius2 = radius * radius
    inside = distance2 < radius2
    env, slot, ends = env[inside], slot[inside], ends[inside]
    base = 1 - distance2[inside] / radius2
    weight = np.zeros(enabled.shape, dtype=dtype)
    weight[env, slot] = (dtype.type(315 / (64 * np.pi)) / (radius2 * radius)) * (base * base * base)

    pair_correction = np.zeros((*pair.shape, 3), dtype=dtype)
    correction = np.zeros_like(pos)
    if epsilon != 0:
        rows = (env[:, None], ends)
        other = (env[:, None], ends[:, ::-1])
        mean_density = density[rows].mean(axis=1)
        factor = epsilon * weight[env, slot] / mean_density
        terms = (factor[:, None] * mass[other])[..., None] * (vel[other] - vel[rows])
        terms[~mobile[rows]] = 0
        pair_correction[env, slot] = terms
        np.add.at(correction, rows, terms)

    transport = vel.copy()
    transport[mobile] += correction[mobile]
    new_pos = pos.copy()
    moving = np.nonzero(mobile & (step[:, None] != 0))
    new_pos[moving] += step[moving[0], None] * transport[moving]
    return dict(weight=weight, pair_correction=pair_correction, correction=correction,
                transport_vel=transport, pos=new_pos, vel=vel.copy())
