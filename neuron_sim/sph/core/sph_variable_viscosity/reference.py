"""Shear-dependent SPH viscosity on a supplied undirected neighbor list."""

import numpy as np

from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather


def sph_variable_viscosity(pos, vel, mass, density, smoothing_length, viscosity, shear_slope,
                           viscosity_min, viscosity_max, dt, valid, pair, pair_valid):
    """Return gradient, strain_rate, shear_rate, viscosity, pair_force, force and new vel.

    pos and vel are (E,N,3); mass, density and valid are (E,N). Each enabled
    pair (E,P,2) contributes once. With V=m/rho, the uncorrected Poly6 estimate
    G_i = sum V_j (v_j-v_i) outer grad_i W has velocity components in rows.
    D = sym(G), gamma = sqrt(2 D:D) in 1/s. Material parameters are scalars
    or (E,N): mu = clip(viscosity + shear_slope * gamma, min, max) in Pa s.
    A negative slope models thinning, a positive slope thickening.

    The SPH viscosity Laplacian uses the arithmetic mean of the endpoint viscosities.
    pair_force (E,P,2,3) is in N. Only velocity advances by dt (scalar or E).
    Unusable particles keep their velocity and have zero derived fields.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    vel = np.asarray(vel, dtype=dtype)
    mass = np.asarray(mass, dtype=dtype)
    density = np.asarray(density, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    if vel.shape != pos.shape or not mass.shape == density.shape == valid.shape == pos.shape[:2]:
        raise ValueError('vel must match pos; particle fields must match its first two axes')
    radius = np.asarray(smoothing_length, dtype=dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('smoothing_length must be a positive finite scalar')
    step = np.asarray(dt, dtype=dtype)
    if step.shape not in ((), (len(pos),)) or not np.isfinite(step).all() or np.any(step < 0):
        raise ValueError('expected nonnegative finite dt scalar or (env,)')
    active = valid & np.isfinite(mass) & (mass > 0) & np.isfinite(density) & (density > 0)
    active &= np.isfinite(pos).all(axis=-1) & np.isfinite(vel).all(axis=-1)

    def material(value):
        field = np.asarray(value, dtype=dtype)
        if field.shape not in ((), mass.shape):
            raise ValueError('expected scalar or (env, particle) material parameter')
        if not np.isfinite(field if not field.ndim else field[active]).all():
            raise ValueError('expected finite material parameters')
        return np.broadcast_to(field, mass.shape)[active]

    base, slope = material(viscosity), material(shear_slope)
    lower, upper = material(viscosity_min), material(viscosity_max)
    if np.any(base < 0) or np.any(lower < 0) or np.any(upper < lower):
        raise ValueError('expected nonnegative viscosity and ordered nonnegative bounds')

    pair = np.asarray(pair)
    flags = np.asarray(pair_valid, dtype=bool)
    if flags.ndim != 2 or len(flags) != len(pos) or pair.shape != (*flags.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    env, slot = np.nonzero(flags)
    ends = pair[env, slot]
    if np.any(ends < 0) or np.any(ends >= pos.shape[1]) or np.any(ends[:, 0] == ends[:, 1]):
        raise ValueError('active pairs require distinct in-range particle IDs')
    keep = active[env[:, None], ends].all(axis=1)
    env, slot, ends = env[keep], slot[keep], ends[keep]
    offset = pos[env, ends[:, 1]] - pos[env, ends[:, 0]]
    distance2 = np.sum(offset * offset, axis=-1)
    distance = np.sqrt(distance2)
    inside = distance < radius
    env, slot, ends = env[inside], slot[inside], ends[inside]
    left, right = (env, ends[:, 0]), (env, ends[:, 1])
    jump = vel[right] - vel[left]
    volume = np.divide(mass, density, out=np.zeros_like(mass), where=active)
    radial = 1 - distance2[inside] / (radius * radius)
    scale = dtype.type(945 / (32 * np.pi)) / radius**5
    derivative = (scale * radial * radial)[:, None] * offset[inside]
    outer = jump[:, :, None] * derivative[:, None, :]
    gradient = np.zeros((*pos.shape, 3), dtype=dtype)
    neighbor_volume = volume[env[:, None], ends[:, ::-1]]
    np.add.at(gradient, (env[:, None], ends), neighbor_volume[..., None, None] * outer[:, None])
    strain = (gradient + gradient.swapaxes(-1, -2)) * 0.5
    shear = np.sqrt(2 * np.sum(np.sum(strain * strain, axis=-1), axis=-1))
    mu = np.zeros_like(mass)
    mu[active] = np.clip(base + slope * shear[active], lower, upper)

    weight = dtype.type(45 / np.pi) / radius**6 * (radius - distance[inside])
    mean = (mu[left] + mu[right]) * 0.5
    drag = mean * (volume[left] * volume[right]) * weight
    pair_force = np.zeros((*pair.shape, 3), dtype=dtype)
    pair_force[env, slot, 0] = drag[:, None] * jump
    pair_force[env, slot, 1] = -pair_force[env, slot, 0]
    force, _ = sph_pair_force_gather(pair, pair_force[:, :, 0], flags, pos.shape[1])
    updated = vel.copy()
    moving = active & (step.reshape(-1, 1) > 0) & np.any(force != 0, axis=-1)
    elapsed = np.broadcast_to(step.reshape(-1, 1), mass.shape)[moving]
    updated[moving] += elapsed[:, None] * (force[moving] / mass[moving, None])
    return dict(gradient=gradient, strain_rate=strain, shear_rate=shear, viscosity=mu,
                pair_force=pair_force, force=force, vel=updated)
