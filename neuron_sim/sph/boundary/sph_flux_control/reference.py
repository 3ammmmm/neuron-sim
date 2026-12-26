"""Signed SPH section flux and inlet mass control."""

import numpy as np


def _crossings(start, end, valid, center, normal, radius):
    owner = np.full(valid.shape, -1, np.int64)
    direction = np.zeros(valid.shape, np.int8)
    first = np.full(valid.shape, np.inf, start.dtype)
    for port, axis in enumerate(normal):
        before = ((start - center[port]) * axis).sum(axis=-1)
        after = ((end - center[port]) * axis).sum(axis=-1)
        hit = valid & ((before > 0) != (after > 0))
        fraction = np.divide(before, before - after, out=np.zeros_like(before), where=hit)
        offset = start - center[port] + fraction[..., None] * (end - start)
        take = hit & (fraction < first) & ((offset * offset).sum(axis=-1) <= radius[port] ** 2)
        first[take] = fraction[take]
        owner[take] = port
        direction[take] = np.where(after[take] > 0, 1, -1)
    return owner, direction


def sph_flux_control(start, end, mass, valid, center, normal, radius, target, dt, frame,
                     applied_mass, lower, upper, kp, ki, history=None, reset=False):
    """Measure one transport step and request signed inlet mass for the next.

    start/end (E,N,3) bracket motion before slot reuse. valid (E,N) selects
    continuous tracks of the same particle; mass (E,N) is its transport mass.
    Shared disks have center/normal (P,3) and radius (P,). The plane belongs
    to the nonpositive side. First disk hit per track wins, including its rim;
    equal segment fractions go to the lowest port. Positive is along normal.

    dt (E,) is positive, also the planning horizon. target is kg/s; lower,
    upper and applied_mass (actual execution of the previous request) are kg.
    Controls broadcast to (E,P). deficit sums target*dt - net_mass without
    clipping. PI uses that step error and a separate integral (both kg), with
    target*dt feedforward. Freeze integration toward an execution shortfall
    or a clipping limit, but allow unwinding. Gains are dimensionless.

    Pass back history unchanged. Non-increasing frame IDs (E,) emit no events
    and retain the pending request. reset clears the entire row instead of
    measuring, allowing frame numbering to restart at zero.
    """
    start = np.asarray(start)
    dtype = start.dtype
    if start.ndim != 3 or start.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 start (env, particle, 3)')
    nenv = len(start)
    end, mass, center, normal, radius = [np.asarray(value, dtype) for value in (end, mass, center, normal, radius)]
    valid = np.asarray(valid, bool)
    if end.shape != start.shape or mass.shape != start.shape[:2] or valid.shape != mass.shape:
        raise ValueError('particle fields must match start')
    if (radius.ndim != 1 or center.shape != (radius.size, 3) or normal.shape != center.shape
            or not all(np.isfinite(value).all() for value in (center, normal, radius))
            or np.any(radius < 0) or not normal.any(axis=1).all()):
        raise ValueError('expected finite disks with nonzero normals and nonnegative radii')
    shape = (nenv, radius.size)
    target, applied_mass, lower, upper, kp, ki = [np.broadcast_to(np.asarray(value, dtype), shape)
                                                for value in (target, applied_mass, lower, upper, kp, ki)]
    dt = np.broadcast_to(np.asarray(dt, dtype), (nenv,))[:, None]
    if (not all(np.isfinite(value).all() for value in (target, applied_mass, lower, upper, kp, ki, dt))
            or np.any(dt <= 0) or np.any(lower > upper) or np.any(kp < 0) or np.any(ki < 0)):
        raise ValueError('expected finite controls, ordered limits, nonnegative gains and positive dt')
    frame = np.broadcast_to(frame, (nenv,))
    reset = np.broadcast_to(np.asarray(reset, bool), (nenv,))
    if frame.dtype.kind != 'i' or np.any(frame < 0):
        raise ValueError('expected nonnegative signed integer frame IDs')
    if history is None:
        history = dict(frame=np.full(nenv, -1, np.int64), deficit=np.zeros(shape, dtype),
                       integral=np.zeros(shape, dtype), request=np.zeros(shape, dtype))
    last = history['frame']
    deficit, integral, request = (history[key] for key in ('deficit', 'integral', 'request'))
    if (last.shape != (nenv,) or last.dtype != np.int64 or np.any(last < -1)
            or any(value.shape != shape or value.dtype != dtype or not np.isfinite(value).all()
                   for value in (deficit, integral, request))):
        raise ValueError('incompatible flux history')

    updated = (frame > last) & ~reset
    active = valid & updated[:, None]
    if (not all(np.isfinite(value[active]).all() for value in (start, end, mass)) or np.any(mass[active] <= 0)):
        raise ValueError('expected finite tracks with positive mass')
    owner, direction = _crossings(np.where(active[..., None], start, 0), np.where(active[..., None], end, 0),
                                  active, center, normal, radius)
    net_mass = np.zeros(shape, dtype)
    rows, slots = np.nonzero(owner >= 0)
    np.add.at(net_mass, (rows, owner[rows, slots]), direction[rows, slots] * mass[rows, slots])

    desired = target * dt
    error = desired - net_mass
    blocked = (last[:, None] >= 0) & (((request > applied_mass) & (error > 0))
                                     | ((request < applied_mass) & (error < 0)))
    trial = np.where(blocked, integral, integral + error)
    command = desired + kp * error + ki * trial
    limited = np.clip(command, lower, upper)
    outward = ((command > upper) & (error > 0)) | ((command < lower) & (error < 0))

    def commit(old, new):
        return np.where(reset[:, None], 0, np.where(updated[:, None], new, old))

    state = dict(frame=np.where(reset, -1, np.maximum(last, frame)), deficit=commit(deficit, deficit + error),
                 integral=commit(integral, np.where(outward, integral, trial)), request=commit(request, limited))
    return dict(history=state, requested_mass=state['request'], updated=updated, owner=owner, direction=direction,
                net_mass=net_mass, flux=net_mass / dt)
