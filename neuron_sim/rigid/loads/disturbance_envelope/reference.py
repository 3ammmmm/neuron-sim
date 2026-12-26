"""Step-averaged disturbances at linearly moving body-local points."""

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.rigid.loads.disturbance_event.reference import disturbance_event


def _phase_moments(start, stop, dt, knots, values):
    """Average amplitude and phase times amplitude in step-relative time."""
    duration = stop - start
    if knots is None:
        low = np.maximum(start, 0)
        width = np.minimum(stop, dt) - low
        gain = width / dt
        return gain, gain * ((low - start) + width / 2) / duration
    if (not np.all(np.isfinite(knots)) or np.any(knots[:, 0] != 0) or np.any(knots[:, -1] != 1)
            or np.any(np.diff(knots) <= 0) or not np.all(np.isfinite(values))):
        raise ValueError("expected finite amplitudes and strictly increasing phases from 0 to 1")
    times = start[:, None] + duration[:, None] * knots
    times[:, -1] = stop
    cuts = np.clip(times, 0, dt)
    width = np.diff(cuts)
    span = duration[:, None] * np.diff(knots)
    fraction = width / span
    change = np.diff(values)
    offset = np.clip(cuts[:, :-1] - times[:, :-1], 0, span)
    first = values[:, :-1] + change * (offset / span)
    delta = change * fraction
    area = (width / dt) * (first + delta / 2)
    phase = (cuts[:, :-1] - start[:, None]) / duration[:, None]
    moment = phase * area + (width / dt) * (width / duration[:, None]) * (first / 2 + delta / 3)
    return area.sum(axis=1), moment.sum(axis=1)


def disturbance_envelope(time, dt, start, stop, body_id, local_pos, local_end, force, torque,
                         xpos, xquat, xipos, xfrc_applied, history=None, *, knots=None, values=None, reset_ids=()):
    """Return (total, overlapping, history) with disturbance_event feedback/reset semantics.

    Supply the selected schedule each frame: (E,N) absolute start/stop times
    and body ids, (E,N,3) local endpoints and world force/free torque. The
    point moves uniformly from local_pos to local_end during [start, stop).
    Optional (E,N,K) phases and signed gains scale both world vectors; omit
    both for unit rectangles. Disable a slot with body_id=0 or stop<=start.

    time is (E,), dt a positive scalar. Poses are held at their current
    values over the step. Overlap is geometric, even for a zero net impulse.
    Reset rows receive fresh schedules and pure user loads. No inputs mutate.
    """
    nenv, nbody, _ = xfrc_applied.shape
    dtype = xfrc_applied.dtype
    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError("expected a finite positive scalar dt")
    if body_id.ndim != 2 or body_id.shape[0] != nenv or body_id.dtype.kind not in 'iu':
        raise ValueError("expected an integer body_id table")
    shape = body_id.shape
    if (time.shape != (nenv,) or start.shape != shape or stop.shape != shape
            or xquat.shape != (nenv, nbody, 4) or dtype not in (np.float32, np.float64)
            or any(field.shape != shape + (3,) for field in (local_pos, local_end, force, torque))
            or any(field.dtype != dtype for field in (time, start, stop, local_pos, local_end, force, torque, xquat))):
        raise ValueError("inconsistent event or pose shape or precision")
    begin = start - time[:, None]
    end = stop - time[:, None]
    active = (np.minimum(end, dt) > np.maximum(begin, 0)) & (body_id > 0) & (body_id < nbody)
    if knots is not None or values is not None:
        if (knots is None or values is None or knots.ndim != 3 or knots.shape[:2] != shape
                or knots.shape[2] < 2 or values.shape != knots.shape or knots.dtype != dtype or values.dtype != dtype):
            raise ValueError("expected matching phase and amplitude tables")
        knots, values = knots[active], values[active]

    gain, moment = _phase_moments(begin[active], end[active], dt, knots, values)
    rows, slots = np.nonzero(active)
    rotation = xquat[rows, body_id[rows, slots]]
    travel = _math.rotate(local_end[active] - local_pos[active], rotation)
    mean_force = np.zeros_like(force)
    mean_torque = np.zeros_like(torque)
    mean_force[active] = gain[:, None] * force[active]
    mean_torque[active] = gain[:, None] * torque[active] + moment[:, None] * np.cross(travel, force[active])

    return disturbance_event(np.zeros(nenv, dtype=int), np.zeros(shape, dtype=int), active.astype(int),
                             body_id, local_pos, mean_force, mean_torque, xpos, xquat, xipos,
                             xfrc_applied, history, reset_ids=reset_ids)
