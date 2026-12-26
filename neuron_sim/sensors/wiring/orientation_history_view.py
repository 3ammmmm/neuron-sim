"""Binds two timed reads of the body orientations to orientation_history_view: shortest-arc attitude and its rate."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames


def run(xquat, time, device, *, start, fraction=1., bodies=None, valid=None, sim=None):
    """Interpolate every body's orientation (or ``bodies``) between ``start`` and the current state.

    ``start`` is ``sim.read('xquat', 'time')`` taken before the steps; the interval is the time between
    the two reads, per environment. ``fraction`` (in [0, 1]) and ``valid`` are given per environment
    and body, or broadcast to it. Returns ``OrientationHistoryView`` with ``(nenv, body)`` leading
    axes; the angular velocities are the constant rates of the arc. ``bodies`` are ids or names; an id
    outside ``[0, nbody)`` raises OutOfRangeError. Nothing is written.
    """
    missing = [name for name in ('xquat', 'time') if name not in start]
    if missing:
        raise ValueError(f"start lacks {', '.join(missing)}; pass sim.read('xquat', 'time') taken before the steps")
    dtype = xquat.dtype
    ids = (np.arange(xquat.shape[1]) if bodies is None
           else _frames.element_ids('body', bodies, xquat.shape[1], None if sim is None else sim._model))
    quat0, quat1 = np.asarray(start['xquat'], dtype)[:, ids], xquat[:, ids]
    shape = quat1.shape[:-1]
    dt = np.ascontiguousarray(np.broadcast_to((time - np.asarray(start['time'], dtype))[:, None], shape))
    fraction = np.ascontiguousarray(np.broadcast_to(np.asarray(fraction, dtype), shape))
    if valid is not None:
        valid = np.ascontiguousarray(np.broadcast_to(np.asarray(valid), shape))
    return ops.run('orientation_history_view', quat0, quat1, fraction, dt, valid=valid, device=device)
