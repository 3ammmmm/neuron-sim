"""Integrated SPH transfers through a translating section."""

import numpy as np


def _validate(state, slots, channels, dtype):
    for name, kind in (('valid', bool), ('particle_id', np.int64)):
        if state[name].shape != slots or state[name].dtype != kind:
            raise ValueError(f'incompatible {name}')
    valid = state['valid']
    for name, tail in (('pos', (3,)), ('vel', (3,)), ('mass', ()), ('temperature', ()),
                       ('heat_capacity', ()), ('concentration', (channels,))):
        field = state[name]
        if field.shape != slots + tail or field.dtype != dtype or not np.isfinite(field[valid]).all():
            raise ValueError(f'incompatible or nonfinite {name}')
    if np.any(state['mass'][valid] <= 0) or np.any(state['heat_capacity'][valid] <= 0):
        raise ValueError('expected positive mass and total heat capacity')
    fractions = state['concentration'][valid]
    if np.any((fractions < 0) | (fractions > 1)):
        raise ValueError('expected concentrations in [0,1]')


def _amounts(state, hit):
    mass = state['mass'][hit]
    return dict(mass=mass, momentum=mass[:, None] * state['vel'][hit],
                enthalpy=state['heat_capacity'][hit] * state['temperature'][hit],
                species=mass[:, None] * state['concentration'][hit])


def sph_section_flux(start, end, center0, center1, half_edges):
    """Read two slot-aligned SPH states without changing either one.

    Both frames supply pos/vel (E,N,3), mass, total heat_capacity, temperature,
    bool valid, int64 particle_id (E,N) and concentration (E,N,C). Only IDs
    valid and unchanged in the same slot contribute. Centers (E,3) translate
    linearly; fixed independent half_edges (E,2,3) span the closed section
    center + uv @ half_edges, |uv| <= 1. Geometry can be shared across E.

    direction (E,N) is +1 along edge0 cross edge1, -1 opposite, 0 on misses.
    fraction in (0,1], world position and local uv are zero on misses.
    Linearly interpolate endpoint extensive quantities at the hit. count,
    mass, world momentum, enthalpy and species have axes (E,2,...) ordered
    positive then negative, integrated over this frame without sign reversal.
    """
    pos = start['pos']
    dtype = pos.dtype
    if pos.ndim != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 positions (E,N,3)')
    slots = pos.shape[:2]
    channels = start['concentration'].shape[-1]
    if not channels:
        raise ValueError('expected at least one concentration channel')
    for state in (start, end):
        _validate(state, slots, channels, dtype)

    def geometry(value, *tail):
        array = np.broadcast_to(np.asarray(value, dtype), (slots[0], *tail))
        if not np.isfinite(array).all():
            raise ValueError('expected finite section geometry')
        return array

    center0 = geometry(center0, 3)
    center1 = geometry(center1, 3)
    edges = geometry(half_edges, 2, 3)
    first, second = edges[:, 0], edges[:, 1]
    normal = np.cross(first, second)
    square = (normal * normal).sum(axis=-1)
    if np.any(square == 0):
        raise ValueError('expected independent half edges')

    tracked = start['valid'] & end['valid'] & (start['particle_id'] == end['particle_id'])
    env, slot = np.nonzero(tracked)
    before = pos[env, slot] - center0[env]
    after = end['pos'][env, slot] - center1[env]
    dist0 = (before * normal[env]).sum(axis=-1)
    dist1 = (after * normal[env]).sum(axis=-1)
    crosses = ((dist0 < 0) & (dist1 >= 0)) | ((dist0 > 0) & (dist1 <= 0))
    env, slot = env[crosses], slot[crosses]
    fraction = dist0[crosses] / (dist0[crosses] - dist1[crosses])

    def interpolate(left, right, weight):
        return np.where(weight == 1, right, left + weight * (right - left))

    relative = interpolate(before[crosses], after[crosses], fraction[:, None])
    dual = np.stack((np.cross(second, normal), np.cross(normal, first)), axis=1)
    uv = (dual[env] * relative[:, None]).sum(axis=-1) / square[env, None]
    inside = (np.abs(uv) <= 1).all(axis=-1)
    hit = env[inside], slot[inside]
    weight = fraction[inside]
    result = dict(direction=np.zeros(slots, np.int8), fraction=np.zeros(slots, dtype),
                  position=np.zeros_like(pos), uv=np.zeros(slots + (2,), dtype))
    result['direction'][hit] = np.where(dist0[crosses][inside] < 0, 1, -1)
    result['fraction'][hit] = weight
    result['uv'][hit] = uv[inside]
    result['position'][hit] = interpolate(pos[hit], end['pos'][hit], weight[:, None])
    bins = hit[0], (result['direction'][hit] < 0).astype(np.intp)
    result['count'] = np.zeros((slots[0], 2), np.int64)
    np.add.at(result['count'], bins, 1)
    final = _amounts(end, hit)
    for name, initial in _amounts(start, hit).items():
        amount = interpolate(initial, final[name], weight if initial.ndim == 1 else weight[:, None])
        result[name] = np.zeros((slots[0], 2) + amount.shape[1:], dtype)
        np.add.at(result[name], bins, amount)
    return result
