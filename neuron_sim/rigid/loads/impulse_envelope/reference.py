"""Finite-duration world impulses applied at moving body-local points."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class ImpulseHistory(NamedTuple):
    end: np.ndarray
    fraction: np.ndarray
    cancelled: np.ndarray
    missed: np.ndarray


class ImpulseResult(NamedTuple):
    xfrc_applied: np.ndarray
    used: np.ndarray
    remaining: np.ndarray
    history: ImpulseHistory


def _integral(knots, heights, lower, upper):
    left = knots[..., :-1]
    width = np.diff(knots, axis=-1)
    if np.any(width <= 0) or np.any(knots[..., 0] != 0) or np.any(knots[..., -1] != 1):
        raise ValueError("knots must increase strictly from 0 to 1")
    first, last = heights[..., :-1], heights[..., 1:]
    total = np.sum(width * ((first + last) * 0.5), axis=-1)
    if np.any(heights < 0) or np.any(total <= 0) or not np.isfinite(total).all():
        raise ValueError("expected nonnegative heights with positive finite area")
    begin = np.clip(lower[..., None] - left, 0, width)
    end = np.clip(upper[..., None] - left, 0, width)
    weight = (begin + end) * 0.5 / width
    mean = (1 - weight) * first + weight * last
    return np.sum((end - begin) * mean, axis=-1) / total


def impulse_envelope(step_start, step_stop, start, stop, body_id, impulse, local_pos,
                     knots, heights, xpos, xquat, xipos, history=None, *, cancel=None, reset_ids=()):
    """Return step-average body loads, cumulative used and unspent impulses, and history.

    Step bounds (E,) and event bounds (E,N) are half-open. Each event has
    (E,N,K) normalized times and relative heights, and (E,N,3) world impulse
    and body-local point. Poses (E,B,3/4) use unit wxyz quaternions. Loads
    (E,B,6) contain world force then torque about xipos, not user loads.

    Feed history back with unchanged schedules. Only time beyond the previous
    high-water mark counts; gaps are not made up. Boolean cancel (E,N) takes
    effect before this step and leaves the unspent balance visible. Reset
    rows start fresh before cancellation. World and invalid bodies are inert.
    """
    if body_id.ndim != 2 or xpos.ndim != 3:
        raise ValueError("expected batched event tables and body poses")
    nenv, _ = body_id.shape
    nbody = xpos.shape[1]
    shape = body_id.shape
    dtype = impulse.dtype
    if dtype not in (np.float32, np.float64) or body_id.dtype.kind not in 'iu':
        raise ValueError("expected real impulses and integer body ids")
    if knots.ndim != 3 or knots.shape[:2] != shape or knots.shape[2] < 2:
        raise ValueError("expected at least two knots per event")
    for field, expected in ((step_start, (nenv,)), (step_stop, (nenv,)), (start, shape),
                            (stop, shape), (impulse, shape + (3,)), (local_pos, shape + (3,)),
                            (knots, knots.shape), (heights, knots.shape), (xpos, (nenv, nbody, 3)),
                            (xipos, (nenv, nbody, 3)), (xquat, (nenv, nbody, 4))):
        if field.shape != expected or field.dtype != dtype:
            raise ValueError("inconsistent shape or precision")
    if not all(np.isfinite(field).all() for field in (step_start, step_stop, start, stop, knots, heights)):
        raise ValueError("expected finite intervals and envelope")
    dt, duration = step_stop - step_start, stop - start
    if not np.isfinite(dt).all() or not np.isfinite(duration).all() or np.any(dt <= 0) or np.any(duration <= 0):
        raise ValueError("expected finite envelope and positive finite intervals")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError("expected integer reset indices")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("reset index outside batch")

    if history is None:
        history = ImpulseHistory(np.full(nenv, -np.inf, dtype), np.zeros(shape, dtype),
                                 np.zeros(shape, bool), np.zeros(shape, bool))
    previous, fraction, cancelled, missed = (field.copy() for field in history)
    if (previous.shape != (nenv,) or previous.dtype != dtype or fraction.shape != shape
            or fraction.dtype != dtype or cancelled.shape != shape or cancelled.dtype != bool
            or missed.shape != shape or missed.dtype != bool):
        raise ValueError("history must match batch and event tables")
    reset = ids.astype(np.intp)
    previous[reset] = -np.inf
    fraction[reset] = 0
    cancelled[reset] = missed[reset] = False
    if cancel is not None:
        if cancel.shape != shape or cancel.dtype != bool:
            raise ValueError("expected boolean cancel mask per event")
        cancelled |= cancel

    missed |= (step_start[:, None] > np.maximum(previous[:, None], start)) & (previous[:, None] < stop)
    begin = np.maximum(previous, step_start)[:, None]
    lower = (np.clip(begin, start, stop) - start) / duration
    upper = (np.clip(step_stop[:, None], start, stop) - start) / duration
    share = _integral(knots, heights, np.minimum(lower, upper), upper)
    valid = ~cancelled & (body_id > 0) & (body_id < nbody)
    share[~valid] = 0
    fraction = np.minimum(1, fraction + share)
    fraction[valid & ~missed & (step_stop[:, None] >= stop)] = 1
    used = impulse * fraction[..., None]

    loads = np.zeros((nenv, nbody, 6), dtype)
    rows, slots = np.nonzero(share > 0)
    target = rows, body_id[rows, slots]
    arm = xpos[target] - xipos[target] + _math.rotate(local_pos[rows, slots], xquat[target])
    force = impulse[rows, slots] * share[rows, slots, None] / dt[rows, None]
    np.add.at(loads, target, np.concatenate((force, np.cross(arm, force)), axis=-1))
    state = ImpulseHistory(np.maximum(previous, step_stop), fraction, cancelled, missed)
    return ImpulseResult(loads, used, impulse - used, state)
