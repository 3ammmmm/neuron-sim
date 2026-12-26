"""Signed SPH transfers through translating planes on a periodic box."""

import numpy as np

from neuron_sim.sph.boundary.sph_periodic_section.static import BINDING as BINDING
from neuron_sim.sph.boundary.sph_periodic_section.static import FRAME


def _validate(frame, slots, sections, dtype):
    for name in FRAME:
        value = frame[name]
        shape = sections if name == 'center' else slots + ((3,) if name in ('pos', 'vel', 'crossings') else ())
        kind = {'particle_id': np.int64, 'generation': np.int64, 'crossings': np.int64, 'valid': bool}.get(name, dtype)
        if value.shape != shape or value.dtype != kind:
            raise ValueError(f'incompatible {name}')
    active = frame['valid']
    for name in ('pos', 'mass', 'vel'):
        if not np.isfinite(frame[name][active]).all():
            raise ValueError(f'nonfinite {name}')
    if not np.isfinite(frame['center']).all() or np.any(frame['mass'][active] <= 0):
        raise ValueError('expected finite centers and positive mass')


def _slots(frame, env):
    slots = np.flatnonzero(frame['valid'][env])
    ids = frame['particle_id'][env, slots]
    generations = frame['generation'][env, slots]
    if np.any(ids < 0) or np.any(generations < 0) or np.unique(ids).size != slots.size:
        raise ValueError('expected unique active IDs and nonnegative IDs and generations')
    return dict(zip(zip(ids, generations, strict=True), slots, strict=True))


def _sample(frame, env, rows, box, axis):
    relative = frame['pos'][env, rows, None] - frame['center'][env]
    phase = ((relative / box) * axis).sum(axis=-1)
    mass = frame['mass'][env, rows, None]
    return phase, np.concatenate((mass, mass * frame['vel'][env, rows]), axis=1)


def _transfers(before, after, turns):
    """Integer image bounds exclude departure. Mean hit time integrates a linear amount."""
    forward = turns + np.floor(after).astype(np.int64) - np.floor(before).astype(np.int64)
    reverse = turns + np.ceil(after).astype(np.int64) - np.ceil(before).astype(np.int64)
    count = np.maximum(forward, 0) + np.minimum(reverse, 0)
    entry = np.where(count > 0, (np.floor(before) + 1) - before, before - (np.ceil(before) - 1))
    exit_gap = np.where(count > 0, after - np.floor(after), np.ceil(after) - after)
    span = np.abs(count).astype(before.dtype) - 1
    distance = entry + span + exit_gap
    weight = np.divide(entry + span / 2, distance, out=np.zeros_like(before), where=count != 0)
    return count, weight


def sph_periodic_section(history, current, box_size, normal):
    """Integrate net mass and world momentum over (history, current].

    Frames contain int64 particle_id/generation, bool valid and positive mass
    (E,N), wrapped pos, cumulative signed int64 crossings and world vel (E,N,3),
    and continuous (unwrapped) center (E,S,3). Box lengths (E,3) and signed
    integer normals (E,S,3) can omit E. Normals are in fractional box coordinates:
    each distinct image satisfies dot(normal, (x-center)/box_size) = integer
    after reducing the normal to primitive indices. The Cartesian normal is
    proportional to normal/box_size. Section order and orientation stay fixed.

    count (E,N,S) uses current slots. Signed mass_flux (E,S) and momentum_flux
    (E,S,3) interpolate extensive quantities linearly, without area/time division.
    Pass the returned history (the history_* ports grouped by frame key) back
    unchanged. Use an all-invalid previous frame to seed a new batch.
    """
    pos = current['pos']
    dtype = pos.dtype
    if pos.ndim != 3 or dtype not in (np.float32, np.float64) or current['center'].ndim != 3:
        raise ValueError('expected floating positions and centers with three axes')
    slots = pos.shape[:2]
    nenv, nsection = slots[0], current['center'].shape[1]
    sections = (nenv, nsection, 3)
    for frame in (history, current):
        _validate(frame, slots, sections, dtype)
    box = np.broadcast_to(np.asarray(box_size, dtype), (nenv, 3))
    indices = np.broadcast_to(normal, sections)
    if not np.isfinite(box).all() or np.any(box <= 0) or indices.dtype.kind != 'i':
        raise ValueError('expected positive finite box lengths and signed integer normals')
    divisor = np.gcd.reduce(indices, axis=-1, keepdims=True)
    if np.any(divisor == 0):
        raise ValueError('zero section normal')
    indices = indices // divisor
    count = np.zeros(slots + (nsection,), np.int64)
    flux = np.zeros((nenv, nsection, 4), dtype)
    for env in range(nenv):
        previous = _slots(history, env)
        active = _slots(current, env)
        shared = [key for key in active if key in previous]
        if not shared:
            continue
        old = np.array([previous[key] for key in shared])
        new = np.array([active[key] for key in shared])
        axis = indices[env].astype(dtype)

        before, initial = _sample(history, env, old, box[env], axis)
        after, final = _sample(current, env, new, box[env], axis)
        delta = current['crossings'][env, new] - history['crossings'][env, old]
        hits, weight = _transfers(before, after, delta @ indices[env].T)
        count[env, new] = hits
        amount = initial[:, None] + weight[..., None] * (final - initial)[:, None]
        amount = np.where(weight[..., None] == 1, final[:, None], amount)
        flux[env] = (hits.astype(dtype)[..., None] * amount).sum(axis=0)
    return dict(count=count, mass_flux=flux[..., 0], momentum_flux=flux[..., 1:],
                history={name: current[name].copy() for name in FRAME})
