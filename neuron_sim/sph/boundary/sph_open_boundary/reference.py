"""Fixed-capacity SPH outlet removal and inlet replenishment."""

import numpy as np


def _flux(state, mask):
    mass = state['mass'][mask]
    return mass.sum(), (mass[:, None] * state['vel'][mask]).sum(axis=0)


def sph_open_boundary(state, planes, samples, rate, dt, budget, cursor, next_id, reset=False):
    """Apply open boundaries to post-step particles without modifying inputs.

    state has pos/vel (E,N,3), mass, valid and int64 particle_id (E,N).
    samples supplies every field except valid and particle_id, including any
    extra state, replacing (E,N) by (E,I,S) for I cyclic inlets of S records.
    IDs start at the caller's fresh next_id (E,). Shared planes (P,4) select
    n.pos > offset; the union is removed once, before any births.

    Add rate (particles/s) times dt (scalar or E) to budget (E,I). Inlet
    order then ascending free slot breaks ties. Only births consume credit
    and advance cursor (E,I); unmet is the whole part of remaining budget.
    Fluxes are per-environment integrated transfers (positive mass in each
    direction, momentum in world axes). reset (E,) clears an environment
    instead of processing it, without booking transfers. Feed state, budget,
    cursor and next_id back into the next call.
    """
    pos = np.asarray(state['pos'])
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    dtype = pos.dtype
    nenv, capacity = pos.shape[:2]
    slots = (nenv, capacity)
    particles = {name: np.array(value, copy=True) for name, value in state.items()}
    valid = particles['valid']
    ids = particles['particle_id']
    if valid.shape != slots or valid.dtype != bool or ids.shape != slots or ids.dtype != np.int64:
        raise ValueError('expected bool valid and int64 particle_id matching slots')
    if particles['vel'].shape != pos.shape or particles['mass'].shape != slots:
        raise ValueError('vel and mass must match pos')
    if particles['vel'].dtype != dtype or particles['mass'].dtype != dtype:
        raise ValueError('pos, vel and mass must have the same precision')
    records = {name: np.asarray(value) for name, value in samples.items()}
    if records.keys() != particles.keys() - {'valid', 'particle_id'} or records['mass'].ndim != 3:
        raise ValueError('expected complete inlet records')
    shape = records['mass'].shape
    if shape[0] != nenv or (shape[1] and not shape[2]):
        raise ValueError('expected samples (env, inlet, nonempty cycle)')
    for name, record in records.items():
        field = particles[name]
        if field.shape[:2] != slots or record.shape != shape + field.shape[2:] or record.dtype != field.dtype:
            raise ValueError(f'incompatible sample field: {name}')

    planes = np.asarray(planes, dtype=dtype)
    if (planes.ndim != 2 or planes.shape[1] != 4 or not np.isfinite(planes).all()
            or np.any(~planes[:, :3].any(axis=1))):
        raise ValueError('expected finite planes (normal xyz, offset) with nonzero normals')
    reset = np.broadcast_to(np.asarray(reset, bool), (nenv,))
    dt = np.broadcast_to(np.asarray(dt, dtype), (nenv,))
    rate = np.broadcast_to(np.asarray(rate, dtype), shape[:2])
    budget = np.array(budget, dtype=dtype, copy=True)
    cursor = np.array(cursor, copy=True)
    next_id = np.array(next_id, copy=True)
    if budget.shape != shape[:2] or cursor.shape != budget.shape or next_id.shape != (nenv,):
        raise ValueError('expected budget/cursor (env, inlet) and next_id (env,)')
    if cursor.dtype != np.int64 or next_id.dtype != np.int64 or np.any(cursor < 0) or np.any(next_id < 0):
        raise ValueError('expected nonnegative int64 cursors and next IDs')
    if any(not np.isfinite(value).all() or np.any(value < 0) for value in (rate, dt, budget)):
        raise ValueError('rate, dt and budget must be finite and nonnegative')
    for source, mask in ((particles, valid & ~reset[:, None]), (records, ~reset)):
        if (any(not np.isfinite(source[key][mask]).all() for key in ('pos', 'vel', 'mass'))
                or np.any(source['mass'][mask] <= 0)):
            raise ValueError('expected finite particles with positive mass')

    budget[reset] = 0
    cursor[reset] = 0
    next_id[reset] = 0
    budget[~reset] += rate[~reset] * dt[~reset, None]
    if np.any(budget > 2 ** (np.finfo(dtype).nmant + 1)):
        raise ValueError('budget exceeds consecutive integer precision')
    requested = budget.astype(np.int64)
    emitted = np.zeros_like(requested)
    removed = np.zeros(slots, bool)
    inlet = np.full(slots, -1, np.int64)
    mass_in = np.zeros(nenv, dtype)
    mass_out = np.zeros_like(mass_in)
    momentum_in = np.zeros((nenv, 3), dtype)
    momentum_out = np.zeros_like(momentum_in)
    for env in range(nenv):
        row = {name: field[env] for name, field in particles.items()}
        if not reset[env]:
            active = np.flatnonzero(valid[env])
            for plane in planes:
                removed[env, active] |= (pos[env, active] * plane[:3]).sum(axis=1) > plane[3]
            mass_out[env], momentum_out[env] = _flux(row, removed[env])
        clear = removed[env] | reset[env]
        for field in row.values():
            field[clear] = 0
        ids[env, clear] = -1
        free = np.flatnonzero(~valid[env])
        for source, demand in enumerate(requested[env]):
            count = min(len(free), int(demand))
            if not count:
                continue
            target, free = free[:count], free[count:]
            start = cursor[env, source]
            if max(start, next_id[env]) > np.iinfo(np.int64).max - count:
                raise OverflowError('cursor or particle ID exhausted')
            offsets = np.arange(count, dtype=np.int64)
            sample = (start + offsets) % shape[2]
            for name, record in records.items():
                row[name][target] = record[env, source, sample]
            ids[env, target] = next_id[env] + offsets
            valid[env, target] = True
            inlet[env, target] = source
            next_id[env] += count
            cursor[env, source] += count
            emitted[env, source] = count
        mass_in[env], momentum_in[env] = _flux(row, inlet[env] >= 0)
    unmet = requested - emitted
    budget -= emitted.astype(dtype)
    return dict(state=particles, removed=removed, inlet=inlet, emitted=emitted, unmet=unmet,
                overflow=unmet.any(axis=1), budget=budget, cursor=cursor, next_id=next_id,
                mass_in=mass_in, mass_out=mass_out, momentum_in=momentum_in, momentum_out=momentum_out)
