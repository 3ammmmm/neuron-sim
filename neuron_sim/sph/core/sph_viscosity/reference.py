"""Symmetric three-dimensional SPH viscosity on supplied undirected pairs."""

import numpy as np

from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather


def sph_viscosity(pos, vel, mass, density, smoothing_length, viscosity, valid, pair, pair_valid):
    """Return Laplacian weights (E,P), endpoint forces (E,P,2,3) and net forces (E,N,3).

    pos (m) and vel (m/s) are (E,N,3); mass (kg), density (kg/m³) and valid
    are (E,N). Shared scalars h (m) and dynamic viscosity mu (Pa s) give
    L = 45/(pi h^6) max(h-r, 0) (m^-5), finite even for coincident particles.
    With V = mass/density, F_i = mu V_i V_j L (vel_j - vel_i) in newtons.
    F_j = -F_i, so pair power is -mu V_i V_j L |vel_j - vel_i|².
    Equal velocities or zero mu leave L unchanged but give zero force.

    Each enabled pair (E,P,2) must name distinct in-range local IDs; repeats
    count separately. Disabled pair_valid (E,P) slots may contain padding.
    Disabled particles, nonfinite states and nonpositive or nonfinite mass
    or density zero incident weights and forces. Arithmetic uses pos precision.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    vel = np.asarray(vel, dtype=pos.dtype)
    mass = np.asarray(mass, dtype=pos.dtype)
    density = np.asarray(density, dtype=pos.dtype)
    valid = np.asarray(valid, dtype=bool)
    if vel.shape != pos.shape or not mass.shape == density.shape == valid.shape == pos.shape[:2]:
        raise ValueError('vel must match pos; mass, density and valid must match its first two axes')
    radius = np.asarray(smoothing_length, dtype=pos.dtype)
    mu = np.asarray(viscosity, dtype=pos.dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('smoothing_length must be a positive finite scalar')
    if mu.ndim or not np.isfinite(mu) or mu < 0:
        raise ValueError('viscosity must be a nonnegative finite scalar')

    pair = np.asarray(pair)
    pair_valid = np.asarray(pair_valid, dtype=bool)
    if pair.ndim != 3 or pair.shape != (len(pos), pair.shape[1], 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2)')
    if pair_valid.shape != pair.shape[:2]:
        raise ValueError('expected pair_valid (env, slot)')
    env, slot = np.nonzero(pair_valid)
    endpoints = pair[env, slot]
    if np.any(endpoints < 0) or np.any(endpoints >= pos.shape[1]) or np.any(endpoints[:, 0] == endpoints[:, 1]):
        raise ValueError('active pairs require two distinct particle IDs in [0, nparticle)')

    usable = valid & (mass > 0) & np.isfinite(mass) & (density > 0) & np.isfinite(density)
    usable &= np.isfinite(pos).all(axis=-1) & np.isfinite(vel).all(axis=-1)
    enabled = usable[env[:, None], endpoints].all(axis=1)
    env, slot = env[enabled], slot[enabled]
    first, second = endpoints[enabled].T
    delta = pos[env, first] - pos[env, second]
    distance = np.sqrt(np.sum(delta * delta, axis=-1))
    inside = distance < radius
    env, slot = env[inside], slot[inside]
    left, right = (env, first[inside]), (env, second[inside])

    weight = np.zeros(pair_valid.shape, dtype=pos.dtype)
    forces = np.zeros((*pair.shape, 3), dtype=pos.dtype)
    scale = pos.dtype.type(45 / np.pi) / radius**6
    weight[env, slot] = scale * (radius - distance[inside])
    volumes = (mass[left] / density[left]) * (mass[right] / density[right])
    drag = mu * volumes * weight[env, slot]
    forces[env, slot, 0] = drag[:, None] * (vel[right] - vel[left])
    forces[env, slot, 1] = -forces[env, slot, 0]
    net, _ = sph_pair_force_gather(pair, forces[:, :, 0], pair_valid, pos.shape[1])
    return weight, forces, net
