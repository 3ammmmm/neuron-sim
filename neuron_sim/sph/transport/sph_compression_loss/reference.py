"""Approach-only artificial viscosity and instantaneous SPH heating."""

import numpy as np

from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather


def sph_compression_loss(pos, vel, mass, density, smoothing_length, sound_speed, valid, pair, pair_valid,
                         *, alpha=1., beta=2.):
    """Evaluate undirected slots using the 3D Poly6 gradient, in pos precision.

    pos and vel are (E,N,3), mass, density and valid (E,N). Sound speed
    broadcasts to (E,N); h, alpha and beta are shared scalars. Invalid or
    nonfinite particles and nonpositive mass, density or sound speed disable
    incident slots. Repeated enabled pairs count separately; padding is ignored.

    For x = x_i-x_j, v = v_i-v_j, q = -x.v > 0 and 0 < r = |x| < h,
    approach_speed = q/r and u = h q/(r² + 0.01 h²). Artificial viscosity
    Pi = (alpha mean(c) u + beta u²)/mean(rho) gives F_i = -m_i m_j Pi grad_i W.
    approach_speed, viscosity and pair_power = -F_i.v (W) are (E,P), zero
    outside compression. pair_force (E,P,2,3) and gathered force (E,N,3)
    are in N. acceleration is (E,N,3); internal_energy_rate (E,N) is specific
    heating (W/kg), half the pair power per end before division by mass.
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
        raise ValueError('particle fields must match pos')
    sound = np.broadcast_to(np.asarray(sound_speed, dtype=dtype), mass.shape)
    radius = np.asarray(smoothing_length, dtype=dtype)
    alpha = np.asarray(alpha, dtype=dtype)
    beta = np.asarray(beta, dtype=dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if any(value.ndim or not np.isfinite(value) or value < 0 for value in (alpha, beta)):
        raise ValueError('expected nonnegative finite alpha and beta')

    pair = np.asarray(pair)
    enabled = np.asarray(pair_valid, dtype=bool)
    if (enabled.ndim != 2 or len(enabled) != len(pos) or pair.shape != (*enabled.shape, 2)
            or pair.dtype.kind not in 'iu'):
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    env, slot = np.nonzero(enabled)
    ends = pair[env, slot]
    if np.any(ends < 0) or np.any(ends >= pos.shape[1]) or np.any(ends[:, 0] == ends[:, 1]):
        raise ValueError('enabled pairs require distinct local particle IDs')

    usable = valid & np.isfinite(pos).all(axis=-1) & np.isfinite(vel).all(axis=-1)
    for field in (mass, density, sound):
        usable &= np.isfinite(field) & (field > 0)
    keep = usable[env[:, None], ends].all(axis=1)
    env, slot, ends = env[keep], slot[keep], ends[keep]
    left, right = (env, ends[:, 0]), (env, ends[:, 1])
    delta = pos[left] - pos[right]
    closing = -np.sum(delta * (vel[left] - vel[right]), axis=-1)
    squared = np.sum(delta * delta, axis=-1)
    radius2 = radius * radius
    active = (closing > 0) & (squared > 0) & (squared < radius2)
    env, slot, ends = env[active], slot[active], ends[active]
    left, right = (env, ends[:, 0]), (env, ends[:, 1])
    closing, squared = closing[active], squared[active]

    speed = np.zeros(enabled.shape, dtype=dtype)
    viscosity = np.zeros_like(speed)
    power = np.zeros_like(speed)
    forces = np.zeros((*pair.shape, 3), dtype=dtype)
    speed[env, slot] = closing / np.sqrt(squared)
    compression = radius * closing / (squared + 0.01 * radius2)
    mean_sound = (sound[left] + sound[right]) * 0.5
    mean_density = (density[left] + density[right]) * 0.5
    stress = (alpha * mean_sound + beta * compression) * compression / mean_density
    viscosity[env, slot] = stress
    radial = 1 - squared / radius2
    slope = dtype.type(945 / (32 * np.pi)) / (radius2 * radius2 * radius) * (radial * radial)
    scale = mass[left] * mass[right] * stress * slope
    forces[env, slot, 0] = scale[:, None] * delta[active]
    forces[env, slot, 1] = -forces[env, slot, 0]
    power[env, slot] = scale * closing

    force, _ = sph_pair_force_gather(pair, forces[:, :, 0], enabled, mass.shape[1])
    acceleration = np.zeros_like(pos)
    np.divide(force, mass[..., None], out=acceleration, where=usable[..., None])
    heating = np.zeros_like(mass)
    np.add.at(heating, (env[:, None], ends), 0.5 * power[env, slot, None])
    np.divide(heating, mass, out=heating, where=usable)
    return dict(approach_speed=speed, viscosity=viscosity, pair_force=forces, pair_power=power,
                force=force, acceleration=acceleration, internal_energy_rate=heating)
