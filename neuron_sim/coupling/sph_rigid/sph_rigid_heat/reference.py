"""Explicit, capacity-limited heat exchange across moving SPH boundaries."""

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm, quat_to_mat


def _load(capacity, index, weight, free):
    total = np.zeros_like(capacity)
    np.add.at(total, index, weight)
    return np.divide(total, capacity, out=np.zeros_like(total), where=free)


def _advance(temperature, capacity, heat, free):
    updated = temperature.copy()
    moving = free & (heat != 0)
    updated[moving] += heat[moving] / capacity[moving]
    return updated


def sph_rigid_heat(pos, volume, temperature, conductivity, heat_capacity, valid,
                   boundary_local, boundary_volume, boundary_valid, body_id, xpos, xquat,
                   body_temperature, body_conductivity, body_heat_capacity, pair, pair_valid,
                   smoothing_length, dt, *, fixed=False):
    """Advance temperatures once in pos precision, without advancing poses.

    Particle, sample and body scalars have shapes (E,N), (E,B), (E,W).
    Vectors append xyz; unit wxyz xquat maps COM-local offsets to world.
    pair (E,P,2) indexes particles and samples, with repeated slots additive.
    Nonfinite fields, nonpositive volumes/capacities and disabled entries do
    not conduct. fixed broadcasts to bodies and prescribes their temperature.

    Each edge has weight w = dt * harmonic(k) * Vp * Vs * 45(h-r)+/(pi h^6).
    Load L = sum(w)/C counts all incident slots per shared capacity (J/K),
    zero for reservoirs. Divide w by max(1,Lp+Lb) so each free endpoint
    takes a convex combination of old temperatures and an isolated pair
    stops at equilibrium. pair_heat (E,P), heat and body_heat are inward J
    (pair sign is particle-side); fixed_heat is the reservoir part of body_heat.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    count = len(pos)
    local, xpos, xquat = (np.asarray(value, dtype=dtype) for value in (boundary_local, xpos, xquat))
    for vector in (local, xpos):
        if vector.ndim != 3 or len(vector) != count or vector.shape[-1] != 3:
            raise ValueError('expected boundary_local (E,B,3) and xpos (E,W,3)')
    if xquat.shape != (*xpos.shape[:2], 4):
        raise ValueError('expected xquat (E,W,4)')

    def fields(shape, *values):
        arrays = tuple(np.asarray(value, dtype=dtype) for value in values)
        if any(array.shape != shape for array in arrays):
            raise ValueError(f'expected scalar fields of shape {shape}')
        return arrays

    volume, temperature, conductivity, heat_capacity = fields(
        pos.shape[:2], volume, temperature, conductivity, heat_capacity)
    body_temperature, body_conductivity, body_heat_capacity = fields(
        xpos.shape[:2], body_temperature, body_conductivity, body_heat_capacity)
    fixed = np.broadcast_to(np.asarray(fixed, bool), body_temperature.shape)
    boundary_volume, = fields(local.shape[:2], boundary_volume)
    valid = np.asarray(valid, bool)
    enabled = np.asarray(boundary_valid, bool)
    body_id = np.asarray(body_id)
    if (valid.shape != volume.shape or enabled.shape != boundary_volume.shape
            or body_id.shape != enabled.shape or body_id.dtype.kind not in 'iu'):
        raise ValueError('expected valid (E,N), boundary_valid and integer body_id (E,B)')
    radius = np.asarray(smoothing_length, dtype=dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    step = np.asarray(dt, dtype=dtype)
    if step.shape not in ((), (count,)) or not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected nonnegative finite dt scalar or (E,)')
    step = np.broadcast_to(step, (count,))

    env, sample = np.nonzero(enabled)
    owner = body_id[env, sample]
    if np.any(owner < 0) or np.any(owner >= xpos.shape[1]):
        raise ValueError('body_id out of range')
    pose = np.isfinite(xpos).all(-1) & np.isfinite(xquat).all(-1) & np.any(xquat != 0, axis=-1)
    usable = np.isfinite(local).all(-1) & enabled
    usable[env, sample] &= pose[env, owner]
    env, sample = np.nonzero(usable)
    body = env, body_id[env, sample]
    boundary_pos = np.zeros_like(local)
    boundary_pos[usable] = xpos[body] + (quat_to_mat(xquat[body]) @ local[usable, :, None])[..., 0]

    active = valid & np.isfinite(pos).all(-1) & np.isfinite(temperature)
    for field in (volume, conductivity, heat_capacity):
        active &= np.isfinite(field) & (field > 0)
    conducting = np.isfinite(body_temperature) & np.isfinite(body_conductivity) & (body_conductivity > 0)
    conducting &= np.isfinite(body_heat_capacity) & (body_heat_capacity > 0)
    usable[env, sample] &= conducting[body]
    usable &= np.isfinite(boundary_volume) & (boundary_volume > 0)

    pair = np.asarray(pair)
    mask = np.asarray(pair_valid, bool)
    if mask.ndim != 2 or len(mask) != count or pair.shape != (*mask.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (E,P,2) and pair_valid (E,P)')
    env, slot = np.nonzero(mask)
    particle, sample = pair[env, slot].T
    if (np.any(particle < 0) or np.any(particle >= pos.shape[1])
            or np.any(sample < 0) or np.any(sample >= local.shape[1])):
        raise ValueError('enabled pair out of range')
    keep = active[env, particle] & usable[env, sample]
    env, slot, particle, sample = (value[keep] for value in (env, slot, particle, sample))
    distance = norm(pos[env, particle] - boundary_pos[env, sample])
    inside = distance < radius
    env, slot, particle, sample = (value[inside] for value in (env, slot, particle, sample))
    fluid = env, particle
    body = env, body_id[env, sample]
    left, right = conductivity[fluid], body_conductivity[body]
    mean = 2 * left * right / (left + right)
    kernel = dtype.type(45 / np.pi) / radius**6 * (radius - distance[inside])
    weight = step[env] * mean * volume[fluid] * boundary_volume[env, sample] * kernel
    free = conducting & ~fixed
    fluid_load = _load(heat_capacity, fluid, weight, active)
    body_load = _load(body_heat_capacity, body, weight, free)
    weight /= np.maximum(1, fluid_load[fluid] + body_load[body])
    exchange = weight * (body_temperature[body] - temperature[fluid])
    pair_heat = np.zeros(mask.shape, dtype=dtype)
    pair_heat[env, slot] = exchange
    heat = np.zeros_like(temperature)
    body_heat = np.zeros_like(body_temperature)
    np.add.at(heat, fluid, exchange)
    np.add.at(body_heat, body, -exchange)
    return dict(boundary_pos=boundary_pos, pair_heat=pair_heat, heat=heat, body_heat=body_heat,
                fixed_heat=np.where(fixed, body_heat, 0),
                temperature=_advance(temperature, heat_capacity, heat, active),
                body_temperature=_advance(body_temperature, body_heat_capacity, body_heat, free))
