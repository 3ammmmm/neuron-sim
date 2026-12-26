"""Two-phase SPH thermocapillary traction and semi-implicit particle step."""

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather
from neuron_sim.sph.core.sph_particle_step import sph_particle_step


def sph_thermocapillary(pos, vel, mass, density, material, temperature, smoothing_length,
                        tension_slope, dt, valid, pair, pair_valid, *, gradient_threshold=0):
    """Reconstruct Poly6 difference gradients from this frame's undirected slots.

    pos and vel are (E,N,3), particle fields (E,N), pair (E,P,2) and
    pair_valid (E,P). Each enabled slot counts once. Normals point from
    material 0 to 1. dt and d(sigma)/dT are scalar or (E,); a nonfinite
    slope disables traction, not reconstruction or free motion.

    For sigma linear in T, traction is slope times the tangential T gradient.
    With mean normal a, apply (|a|² I - aaᵀ) to the mean traction, weighted
    by V_i V_j |grad W| (area). Phase 0 receives this force, phase 1 its
    reaction. Opposing normals cancel. pair_force follows input slot order.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    vel = np.asarray(vel, dtype=dtype)
    mass = np.asarray(mass, dtype=dtype)
    density = np.asarray(density, dtype=dtype)
    temperature = np.asarray(temperature, dtype=dtype)
    material = np.asarray(material)
    valid = np.asarray(valid, dtype=bool)
    fields = (mass, density, material, temperature, valid)
    if vel.shape != pos.shape or any(field.shape != pos.shape[:2] for field in fields):
        raise ValueError('particle fields must match pos')
    if material.dtype.kind not in 'biu' or np.any(valid & (material != 0) & (material != 1)):
        raise ValueError('valid particles require integer material 0 or 1')
    radius = np.asarray(smoothing_length, dtype=dtype)
    threshold = np.asarray(gradient_threshold, dtype=dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('smoothing_length must be a positive finite scalar')
    if threshold.ndim or not np.isfinite(threshold) or threshold < 0:
        raise ValueError('gradient_threshold must be a nonnegative finite scalar')
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(pos),))
    if not np.isfinite(step).all() or np.any(step < 0):
        raise ValueError('dt must be finite and nonnegative')
    slope = np.broadcast_to(np.asarray(tension_slope, dtype=dtype), (len(pos),))
    slope = np.where(np.isfinite(slope), slope, 0)

    pair = np.asarray(pair)
    flags = np.asarray(pair_valid, dtype=bool)
    if flags.ndim != 2 or len(flags) != len(pos) or pair.shape != (*flags.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    env, slot = np.nonzero(flags)
    ends = pair[env, slot]
    if np.any(ends < 0) or np.any(ends >= pos.shape[1]) or np.any(ends[:, 0] == ends[:, 1]):
        raise ValueError('active pairs require distinct local particle IDs')
    active = valid & np.isfinite(temperature) & np.isfinite(pos).all(-1) & np.isfinite(vel).all(-1)
    active &= (mass > 0) & np.isfinite(mass) & (density > 0) & np.isfinite(density)
    volume = np.divide(mass, density, out=np.zeros_like(mass), where=active)
    keep = active[env[:, None], ends].all(axis=1)
    env, slot, ends = env[keep], slot[keep], ends[keep]
    delta = pos[env, ends[:, 1]] - pos[env, ends[:, 0]]
    distance2 = np.sum(delta * delta, axis=-1)
    radius2 = radius * radius
    inside = (distance2 > 0) & (distance2 < radius2)
    env, slot, ends = env[inside], slot[inside], ends[inside]
    left, right = (env, ends[:, 0]), (env, ends[:, 1])
    scale = dtype.type(945 / (32 * np.pi)) / (radius2 * radius2 * radius)
    radial = 1 - distance2[inside] / radius2
    kernel = (scale * radial * radial)[:, None] * delta[inside]
    weights = volume[env[:, None], ends[:, ::-1], None] * kernel[:, None, :]

    def reconstruct(jump):
        result = np.zeros_like(pos)
        np.add.at(result, (env[:, None], ends), weights * jump[:, None, None])
        return result

    phase_jump = material[right].astype(dtype) - material[left].astype(dtype)
    gradient = reconstruct(phase_jump)
    temperature_gradient = reconstruct(temperature[right] - temperature[left])
    length = norm(gradient)
    interface = length > threshold
    normal = np.zeros_like(pos)
    normal[interface] = gradient[interface] / length[interface, None]
    parallel = np.sum(normal * temperature_gradient, axis=-1, keepdims=True)
    tangent = np.where(interface[..., None], temperature_gradient - parallel * normal, 0)
    traction = slope[:, None, None] * tangent

    mean = (normal[left] + normal[right]) * 0.5
    stress = (traction[left] + traction[right]) * 0.5
    projected = np.sum(mean * mean, axis=-1, keepdims=True) * stress
    projected -= np.sum(mean * stress, axis=-1, keepdims=True) * mean
    area = volume[left] * volume[right] * norm(kernel)
    signed = np.where(interface[left] & interface[right], phase_jump * area, 0)
    pair_force = np.zeros((*pair.shape, 3), dtype=dtype)
    pair_force[env, slot, 0] = signed[:, None] * projected
    pair_force[env, slot, 1] = -pair_force[env, slot, 0]
    force, _ = sph_pair_force_gather(pair, pair_force[:, :, 0], flags, pos.shape[1])
    new_pos, new_vel, _ = sph_particle_step(pos, vel, mass, force, 0, step, active)
    return dict(gradient=gradient, normal=normal, interface=interface, temperature_gradient=temperature_gradient,
                tangent=tangent, traction=traction, pair_force=pair_force, force=force, pos=new_pos, vel=new_vel)
