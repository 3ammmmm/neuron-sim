"""Batched asynchronous observation delivery."""

from typing import NamedTuple

import numpy as np


class ScheduleResult(NamedTuple):
    queue: np.ndarray
    queued_step: np.ndarray
    observation: np.ndarray
    source_step: np.ndarray
    valid: np.ndarray


def _clock(name, values, shape):
    values = np.asarray(values)
    if values.dtype.kind not in "iu" or np.any(values < 0) or np.any(values > np.iinfo(np.int64).max):
        raise ValueError(f"{name} must contain nonnegative int64-compatible integers")
    return np.broadcast_to(values.astype(np.int64, copy=False), shape)


def observation_schedule(obs, step, period, phase, delay, state=None, *, active=None, reset_ids=()) -> ScheduleResult:
    """Advance one frame of (environment, group, ...) float observations.

    Pass the previous result as state. Fixed clocks broadcast to (E, G);
    step is scalar or (E,), strictly increasing on active calls between resets.
    Reset rows first, then sample when step % period == phase. Slot s % K
    stores source s, with K = max(delay) + 1. The queue has shape (E, G, K, ...).
    Inactive rows freeze. On resumption consume all overdue samples, keeping
    the newest, including any immediate sample. Missing readings are zero
    with source -1 and valid False. Inputs are not modified.
    """
    if obs.ndim < 2 or obs.dtype not in (np.float32, np.float64):
        raise ValueError("obs must be a float32 or float64 grouped frame")
    shape = obs.shape[:2]
    nenv = shape[0]
    now = _clock("step", step, (nenv,))[:, None]
    period = _clock("period", period, shape)
    phase = _clock("phase", phase, shape)
    delay = _clock("delay", delay, shape)
    if np.any(phase >= period):
        raise ValueError("phase must be smaller than a positive period")
    active = np.ones(nenv, dtype=bool) if active is None else np.asarray(active)
    if active.shape != (nenv,) or active.dtype != np.bool_:
        raise ValueError("active must be a boolean vector per environment")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("reset_ids must be a one-dimensional integer sequence")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("reset_ids outside batch")
    ids = ids.astype(np.intp, copy=False)

    capacity = int(delay.max(initial=0)) + 1
    slots = (*shape, capacity)
    queue_shape = (*slots, *obs.shape[2:])
    if state is None:
        queue = np.zeros(queue_shape, obs.dtype)
        queued = np.full(slots, -1, np.int64)
        held = np.zeros_like(obs)
        source = np.full(shape, -1, np.int64)
    else:
        for field, size, dtype in (
            (state.queue, queue_shape, obs.dtype),
            (state.queued_step, slots, np.int64),
            (state.observation, obs.shape, obs.dtype),
            (state.source_step, shape, np.int64),
        ):
            if field.shape != size or field.dtype != dtype:
                raise ValueError("state does not match frame or queue capacity")
        queue, queued, held, source = (field.copy() for field in state[:4])
        queue[ids] = held[ids] = 0
        queued[ids] = source[ids] = -1

    due = active[:, None, None] & (queued >= 0) & (queued <= (now - delay)[..., None])
    rows, groups = np.nonzero(due.any(axis=2))
    latest = np.where(due, queued, -1).argmax(axis=2)[rows, groups]
    held[rows, groups] = queue[rows, groups, latest]
    source[rows, groups] = queued[rows, groups, latest]
    queue[due] = 0
    queued[due] = -1

    sample = active[:, None] & (now % period == phase)
    immediate = sample & (delay == 0)
    held[immediate] = obs[immediate]
    source[immediate] = np.broadcast_to(now, shape)[immediate]
    rows, groups = np.nonzero(sample & (delay > 0))
    steps = now[rows, 0]
    indices = rows, groups, steps % capacity
    queue[indices] = obs[rows, groups]
    queued[indices] = steps
    return ScheduleResult(queue, queued, held, source, source >= 0)
