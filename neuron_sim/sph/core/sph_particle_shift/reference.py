"""Snapshot SPH particle redistribution and first-order field transport."""

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm


def sph_particle_shift(pos, vel, mass, density, smoothing_length, strength, max_shift,
                       valid, fixed, pair, pair_valid, surface_normal):
    """Shift down the concentration gradient using undirected (E,P,2) local pairs.

    pos, vel and outward surface_normal are (E,N,3); zero normal means interior.
    Particle scalars and masks are (E,N). Each enabled slot counts once per end.
    Fixed particles contribute but do not move. Invalid states and nonpositive
    or nonfinite masses/densities are excluded. All results use pos precision.

    C_i = sum V_j W_ij includes self, with V=m/rho and the 3D Poly6 kernel.
    Remove outward motion from -strength*h^2*grad C before bounding its norm
    by max_shift (length). For f=vel,density use grad f_i = sum V_j (f_j-f_i)
    grad_i W_ij and return f + grad f @ shift. Velocity components precede
    derivative axes. The caller chooses a shift small enough for positive density.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    dtype = pos.dtype
    vel = np.asarray(vel, dtype=dtype)
    normal = np.asarray(surface_normal, dtype=dtype)
    mass = np.asarray(mass, dtype=dtype)
    density = np.asarray(density, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    fixed = np.asarray(fixed, dtype=bool)
    if vel.shape != pos.shape or normal.shape != pos.shape:
        raise ValueError('vel and surface_normal must match pos')
    if not mass.shape == density.shape == valid.shape == fixed.shape == pos.shape[:2]:
        raise ValueError('particle fields must match pos')
    radius = np.asarray(smoothing_length, dtype=dtype)
    strength = np.asarray(strength, dtype=dtype)
    limit = np.asarray(max_shift, dtype=dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if any(value.ndim or not np.isfinite(value) or value < 0 for value in (strength, limit)):
        raise ValueError('expected finite nonnegative strength and max_shift')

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
    if not np.isfinite(normal[mobile]).all():
        raise ValueError('expected finite surface normals for mobile particles')
    keep = active[env[:, None], ends].all(axis=1)
    env, ends = env[keep], ends[keep]
    delta = pos[env, ends[:, 1]] - pos[env, ends[:, 0]]
    radius2 = radius * radius
    base = np.maximum(1 - np.sum(delta * delta, axis=-1) / radius2, 0)
    peak = dtype.type(315 / (64 * np.pi)) / (radius2 * radius)
    weight = peak * base * base * base
    derivative = (6 * peak / radius2 * base * base)[:, None] * delta

    volume = np.zeros_like(density)
    np.divide(mass, density, out=volume, where=active)
    concentration = volume * peak
    gradient = np.zeros_like(pos)
    vel_gradient = np.zeros((*pos.shape, 3), dtype=dtype)
    density_gradient = np.zeros_like(pos)
    rows = (env[:, None], ends)
    other = (env[:, None], ends[:, ::-1])
    weighted = volume[other][..., None] * np.stack((derivative, -derivative), axis=1)
    np.add.at(concentration, rows, volume[other] * weight[:, None])
    np.add.at(gradient, rows, weighted)
    np.add.at(vel_gradient, rows, (vel[other] - vel[rows])[..., None] * weighted[..., None, :])
    np.add.at(density_gradient, rows, (density[other] - density[rows])[..., None] * weighted)

    shift = np.zeros_like(pos)
    shift[mobile] = -strength * radius2 * gradient[mobile]
    boundary = normal[mobile]
    length = norm(boundary)
    unit = boundary / np.where(length > 0, length, 1)[:, None]
    outward = np.maximum(np.sum(shift[mobile] * unit, axis=-1), 0)
    shift[mobile] -= outward[:, None] * unit
    distance = norm(shift)
    clipped = distance > limit
    shift[clipped] *= (limit / distance[clipped])[:, None]

    moving = np.any(shift != 0, axis=-1)
    new_pos, new_vel, new_density = pos.copy(), vel.copy(), density.copy()
    new_pos[moving] += shift[moving]
    new_vel[moving] += np.sum(vel_gradient[moving] * shift[moving, None, :], axis=-1)
    new_density[moving] += np.sum(density_gradient[moving] * shift[moving], axis=-1)
    return dict(concentration=concentration, gradient=gradient, shift=shift, vel_gradient=vel_gradient,
                density_gradient=density_gradient, pos=new_pos, vel=new_vel, density=new_density)
