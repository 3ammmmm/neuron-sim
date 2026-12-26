"""Directional SPH heat exchange on undirected neighbor slots."""

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm


def sph_tensor_conduction(pos, mass, density, temperature, principal, rotation, heat_capacity,
                          smoothing_length, dt, valid, pair, pair_valid):
    """Advance temperatures simultaneously in the precision of pos (E,N,3).

    Columns of rotation (E,N,3,3) are the world axes of principal (E,N,3).
    Scalar particle fields are (E,N); heat_capacity is total J/K. Invalid
    particles have zero tensor and retain their input temperature. Each enabled
    pair (E,P,2) with 0 < distance < smoothing_length contributes once.
    pair_conductivity is the harmonic mean of the two directional projections.
    Rates are positive inward (W); heat is the net energy increment (J).
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    shape = pos.shape[:2]
    fields = [np.asarray(value, dtype) for value in (mass, density, temperature, heat_capacity)]
    mass, density, temperature, heat_capacity = fields
    valid = np.asarray(valid, bool)
    principal = np.asarray(principal, dtype)
    rotation = np.asarray(rotation, dtype)
    if any(value.shape != shape for value in (*fields, valid)):
        raise ValueError('scalar particle fields must match pos')
    if principal.shape != pos.shape or rotation.shape != (*pos.shape, 3):
        raise ValueError('expected three principal values and a 3x3 rotation per particle')
    radius = np.asarray(smoothing_length, dtype)
    step = np.asarray(dt, dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if step.shape not in ((), (len(pos),)) or not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected nonnegative finite dt scalar or (env,)')

    pair = np.asarray(pair)
    enabled = np.asarray(pair_valid, bool)
    if (enabled.ndim != 2 or len(enabled) != len(pos) or pair.shape != (*enabled.shape, 2)
            or pair.dtype.kind not in 'iu'):
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    env, slot = np.nonzero(enabled)
    ends = pair[env, slot]
    if np.any(ends < 0) or np.any(ends >= shape[1]) or np.any(ends[:, 0] == ends[:, 1]):
        raise ValueError('enabled pairs require distinct local particle IDs')

    active = valid & np.isfinite(pos).all(-1) & (mass > 0) & (density > 0) & (heat_capacity > 0)
    for value in fields:
        active &= np.isfinite(value)
    active &= (np.isfinite(principal) & (principal >= 0)).all(-1)
    tolerance = 16 * np.finfo(dtype).eps
    active &= (np.isfinite(rotation) & (np.abs(rotation) <= 1 + tolerance)).all((-2, -1))
    frames = rotation[active]
    gram = frames.swapaxes(-1, -2) @ frames
    orthogonal = np.abs(gram - np.eye(3, dtype=dtype)) <= tolerance
    active[active] = orthogonal.all((-2, -1)) & (np.linalg.det(frames) > 0)
    frames = rotation[active]
    tensor = np.zeros_like(rotation)
    tensor[active] = (frames * principal[active, None, :]) @ frames.swapaxes(-1, -2)

    keep = active[env[:, None], ends].all(-1)
    env, slot, ends = env[keep], slot[keep], ends[keep]
    delta = pos[env, ends[:, 1]] - pos[env, ends[:, 0]]
    distance = norm(delta)
    inside = (distance > 0) & (distance < radius)
    env, slot, ends = env[inside], slot[inside], ends[inside]
    rows = (env[:, None], ends)
    direction = delta[inside] / distance[inside, None]
    local = np.sum(rotation[rows] * direction[:, None, :, None], axis=-2)
    projected = np.sum(principal[rows] * local**2, axis=-1)
    low, high = np.sort(projected, axis=-1).T
    ratio = np.divide(low, high, out=np.zeros_like(low), where=high > 0)
    mean = low * (2 / (1 + ratio))
    pair_conductivity = np.zeros(enabled.shape, dtype)
    pair_conductivity[env, slot] = mean
    volume = mass[rows] / density[rows]
    kernel = dtype.type(45 / np.pi) * (radius - distance[inside]) / radius**6
    first, second = temperature[rows].T
    flux = mean * volume.prod(axis=-1) * kernel * (second - first)
    pair_heat_rate = np.zeros(pair.shape, dtype)
    flowing = flux != 0
    pair_heat_rate[env[flowing], slot[flowing], 0] = flux[flowing]
    pair_heat_rate[env[flowing], slot[flowing], 1] = -flux[flowing]
    heat_rate = np.zeros(shape, dtype)
    np.add.at(heat_rate, rows, pair_heat_rate[env, slot])
    heat = np.broadcast_to(step, (len(pos),))[:, None] * heat_rate
    updated = temperature.copy()
    moving = heat != 0
    updated[moving] += heat[moving] / heat_capacity[moving]
    return dict(tensor=tensor, pair_conductivity=pair_conductivity, pair_heat_rate=pair_heat_rate,
                heat_rate=heat_rate, heat=heat, temperature=updated)
