"""SPH vorticity confinement over a supplied undirected neighbor graph."""

import numpy as np


def sph_vorticity(pos, vel, mass, density, smoothing_length, epsilon, dt, valid, fixed, pair, pair_valid):
    """Return curl, gradient, acceleration, correction and exit vel in pos precision (E,N,3).

    For each endpoint i, use G_ij = (m_j/rho_j) grad_i W_poly6 and sum
    G_ij cross (v_j-v_i) for curl, then G_ij (|curl_j|-|curl_i|) for gradient.
    Acceleration is epsilon (a speed) times unit gradient cross curl, zero
    for zero gradient. Explicit epsilon=0 disables confinement, not diagnostics.
    Fixed samples contribute to both sums but receive no acceleration or kick.
    Particle scalars/masks are (E,N); dt is scalar or (E,). Each enabled
    pair (E,P,2) counts once, including repeated slots. Invalid state or
    nonpositive/nonfinite mass or density excludes both ends of that interaction.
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
    keep = active[env[:, None], ends].all(axis=1)
    env, ends = env[keep], ends[keep]
    delta = pos[env, ends[:, 1]] - pos[env, ends[:, 0]]
    squared = np.sum(delta * delta, axis=-1)
    radius2 = radius * radius
    inside = squared < radius2
    rows = (env[inside, None], ends[inside])
    other = (rows[0], rows[1][:, ::-1])
    radial = 1 - squared[inside] / radius2
    scale = dtype.type(945 / (32 * np.pi)) / (radius2 * radius2 * radius)
    grad = (scale * radial * radial)[:, None] * delta[inside]
    weighted = (mass[other] / density[other])[..., None] * np.stack((grad, -grad), axis=1)

    curl = np.zeros_like(pos)
    np.add.at(curl, rows, np.cross(weighted, vel[other] - vel[rows]))
    strength = np.linalg.norm(curl, axis=-1)
    gradient = np.zeros_like(pos)
    np.add.at(gradient, rows, weighted * (strength[other] - strength[rows])[..., None])

    length = np.linalg.norm(gradient, axis=-1)
    moving = active & ~fixed & (length > 0) & (epsilon > 0)
    acceleration = np.zeros_like(pos)
    normal = gradient[moving] / length[moving, None]
    acceleration[moving] = epsilon * np.cross(normal, curl[moving])
    correction = step[:, None, None] * acceleration
    velocity = vel.copy()
    changed = correction != 0
    velocity[changed] += correction[changed]
    return dict(curl=curl, gradient=gradient, acceleration=acceleration, correction=correction, vel=velocity)
