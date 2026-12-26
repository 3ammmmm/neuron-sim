"""Two-phase SPH indicator reconstruction and symmetric interface repulsion."""

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather


def sph_multiphase(pos, vel, mass, density, material, smoothing_length, pair_coefficient, dt, valid,
                   pair, pair_valid, *, gradient_threshold=0):
    """Return gradient, normal, interface, pair_force, force and updated vel.

    States (E,N,3) and particle fields (E,N) use pos precision; material is
    the binary indicator c. Each enabled undirected slot (E,P,2) counts once.
    With V=m/rho and the 3D Poly6 kernel, g_i=sum V_j (c_j-c_i) grad_i W.
    Normals point from 0 to 1 where |g| exceeds the threshold (1/m).

    Only unlike interface endpoints interact. The shared nonnegative pressure
    p_01=p_10 (Pa) gives F_i=-p_01 V_i V_j |(n_i+n_j)/2|² grad_i W, F_j=-F_i.
    This central force vanishes for opposing normals. pair_force (E,P,2,3)
    follows slot order. dt (s) is scalar or (E,); positions are not advanced.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    vel = np.asarray(vel, dtype=pos.dtype)
    mass = np.asarray(mass, dtype=pos.dtype)
    density = np.asarray(density, dtype=pos.dtype)
    valid = np.asarray(valid, dtype=bool)
    material = np.asarray(material)
    if vel.shape != pos.shape or not mass.shape == density.shape == valid.shape == material.shape == pos.shape[:2]:
        raise ValueError('vel must match pos; particle fields must match its first two axes')
    if material.dtype.kind not in 'biu' or np.any(valid & (material != 0) & (material != 1)):
        raise ValueError('valid particles require integer material 0 or 1')
    radius = np.asarray(smoothing_length, dtype=pos.dtype)
    pressure = np.asarray(pair_coefficient, dtype=pos.dtype)
    threshold = np.asarray(gradient_threshold, dtype=pos.dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('smoothing_length must be a positive finite scalar')
    for value in (pressure, threshold):
        if value.ndim or not np.isfinite(value) or value < 0:
            raise ValueError('pair_coefficient and gradient_threshold must be nonnegative finite scalars')
    step = np.broadcast_to(np.asarray(dt, dtype=pos.dtype), (len(pos),))
    if not np.isfinite(step).all() or np.any(step < 0):
        raise ValueError('dt must be finite and nonnegative')

    pair = np.asarray(pair)
    flags = np.asarray(pair_valid, dtype=bool)
    if flags.ndim != 2 or len(flags) != len(pos) or pair.shape != (*flags.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    env, slot = np.nonzero(flags)
    endpoints = pair[env, slot]
    first, second = endpoints.T
    if np.any(endpoints < 0) or np.any(endpoints >= pos.shape[1]) or np.any(first == second):
        raise ValueError('active pairs require distinct in-range particle IDs')

    active = valid & (mass > 0) & np.isfinite(mass) & (density > 0) & np.isfinite(density)
    active &= np.isfinite(pos).all(axis=-1) & np.isfinite(vel).all(axis=-1)
    volume = np.divide(mass, density, out=np.zeros_like(mass), where=active)
    keep = active[env, first] & active[env, second]
    keep &= material[env, first] != material[env, second]
    env, slot, first, second = env[keep], slot[keep], first[keep], second[keep]
    delta = pos[env, second] - pos[env, first]
    distance2 = np.sum(delta * delta, axis=-1)
    radius2 = radius * radius
    inside = (distance2 > 0) & (distance2 < radius2)
    env, slot = env[inside], slot[inside]
    left, right = (env, first[inside]), (env, second[inside])
    radial = 1 - distance2[inside] / radius2
    scale = pos.dtype.type(945 / (32 * np.pi)) / (radius2 * radius2 * radius)
    kernel_grad = (scale * radial * radial)[:, None] * delta[inside]
    jump = material[right].astype(pos.dtype) - material[left].astype(pos.dtype)
    directed = jump[:, None] * kernel_grad
    gradient = np.zeros_like(pos)
    terms = np.stack((volume[right][:, None] * directed, volume[left][:, None] * directed), axis=1)
    np.add.at(gradient, (env[:, None], pair[env, slot]), terms)
    length = norm(gradient)
    interface = length > threshold
    normal = np.zeros_like(pos)
    normal[interface] = gradient[interface] / length[interface, None]

    mean = (normal[left] + normal[right]) * 0.5
    strength = pressure * (volume[left] * volume[right]) * np.sum(mean * mean, axis=-1)
    strength = np.where(interface[left] & interface[right], strength, 0)
    pair_force = np.zeros((*pair.shape, 3), dtype=pos.dtype)
    pair_force[env, slot, 0] = -strength[:, None] * kernel_grad
    pair_force[env, slot, 1] = -pair_force[env, slot, 0]
    force, _ = sph_pair_force_gather(pair, pair_force[:, :, 0], flags, pos.shape[1])
    updated = vel.copy()
    moving = np.nonzero((step[:, None] > 0) & np.any(force != 0, axis=-1))
    updated[moving] += step[moving[0], None] * (force[moving] / mass[moving][:, None])
    return dict(gradient=gradient, normal=normal, interface=interface, pair_force=pair_force, force=force, vel=updated)
