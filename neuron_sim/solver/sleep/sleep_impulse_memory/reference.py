"""Per-body impulse memory and island sleep transitions."""

from typing import NamedTuple

import numpy as np


class History(NamedTuple):
    body_id: np.ndarray
    activity: np.ndarray
    quiet_time: np.ndarray
    asleep: np.ndarray


class MemoryResult(NamedTuple):
    history: History
    load: np.ndarray
    single: np.ndarray
    accumulated: np.ndarray
    wake: np.ndarray
    active: np.ndarray


def _inherit(body_id, dynamic, history, reset, dtype):
    shape = body_id.shape
    state = History(body_id.copy(), np.zeros(shape, dtype), np.zeros(shape, dtype), np.zeros(shape, bool))
    if history is None:
        return state
    old = history.body_id
    if (old.ndim != 2 or old.shape[0] != shape[0] or old.dtype.kind not in 'iu'
            or any(field.shape != old.shape for field in history[1:]) or history.asleep.dtype != bool
            or history.activity.dtype != dtype or history.quiet_time.dtype != dtype):
        raise ValueError('inconsistent history')
    for env in np.flatnonzero(~reset):
        lookup = {int(key): slot for slot, key in enumerate(old[env])}
        if len(lookup) != old.shape[1]:
            raise ValueError('duplicate history ID')
        previous = np.array([lookup.get(int(key), -1) for key in body_id[env]], dtype=np.intp)
        keep = dynamic[env] & (previous >= 0)
        for dest, source in zip(state[1:], history[1:], strict=True):
            dest[env, keep] = source[env, previous[keep]]
    for field in (state.activity, state.quiet_time):
        if not np.isfinite(field).all() or (field < 0).any():
            raise ValueError('invalid inherited activity or time')
    return state


def run(body_id, body_island, dynamic, target, source_id, impulse, valid, dt, *, decay_rate,
        single_limit, accumulated_limit, quiet_limit, sleep_duration, history=None, reset=False) -> MemoryResult:
    """Advance one frame. Body arrays (E,B) use unique IDs within each stable environment.

    Event arrays (E,S) address current body slots. Count the absolute scalar impulse
    of the first valid occurrence per (target, source_id) each frame. Independent
    impacts on one body need distinct IDs. Memory = exp(-rate*dt)*old + load.
    Nonnegative labels group dynamic bodies; -1 is isolated. Island sums reaching
    either limit or a mixed sleep state restart the island awake. Otherwise awake
    islands accrue the minimum clock plus dt while memory is at most quiet_limit.
    Sleeping islands hold until woken. Only transitions emit wake; active selects
    this step's advancing bodies. Pass history back, including after a reorder.

    Parameters are scalar or (E,). Zero dt freezes state; reset takes precedence,
    clearing to awake. Both ignore events and suppress advancement and triggers.
    """
    nenv, nbody = body_id.shape
    if (body_id.dtype.kind not in 'iu' or body_island.shape != body_id.shape or body_island.dtype.kind != 'i'
            or (body_island < -1).any() or dynamic.shape != body_id.shape or dynamic.dtype != bool
            or any(len(np.unique(row)) != nbody for row in body_id)):
        raise ValueError('expected unique body IDs, island labels and dynamic mask')
    dtype = impulse.dtype
    if (impulse.ndim != 2 or impulse.shape[0] != nenv or dtype not in (np.float32, np.float64)
            or any(field.shape != impulse.shape for field in (target, source_id, valid))
            or target.dtype.kind not in 'iu' or source_id.dtype.kind not in 'iu' or valid.dtype != bool):
        raise ValueError('expected integer targets and sources, floating impulses and boolean validity')
    params = [np.broadcast_to(np.asarray(value, dtype=dtype), (nenv,)) for value in
              (dt, decay_rate, single_limit, accumulated_limit, quiet_limit, sleep_duration)]
    step, rate, peak, total, quiet, duration = params
    if (not np.isfinite(params).all() or np.any(np.asarray(params) < 0) or (peak == 0).any()
            or (total == 0).any() or (quiet >= total).any()):
        raise ValueError('invalid step, decay, thresholds or duration')
    reset = np.broadcast_to(reset, (nenv,))
    if reset.dtype != bool:
        raise ValueError('expected boolean reset')
    state = _inherit(body_id, dynamic, history, reset, dtype)
    load = np.zeros_like(state.activity)
    single, accumulated, wake, active = (np.zeros_like(dynamic) for _ in range(4))
    for env in np.flatnonzero((step > 0) & ~reset):
        slots = np.flatnonzero(valid[env])
        bodies = target[env, slots]
        if ((bodies < 0) | (bodies >= nbody)).any():
            raise ValueError('invalid event target')
        seen = set()
        for slot, body in zip(slots, bodies, strict=True):
            key = body, source_id[env, slot]
            if dynamic[env, body] and key not in seen:
                seen.add(key)
                load[env, body] += abs(impulse[env, slot])
        if not np.isfinite(load[env]).all():
            raise ValueError('nonfinite impulse load')
        state.activity[env] *= np.exp(-rate[env] * step[env])
        state.activity[env] += load[env]
        moving = np.flatnonzero(dynamic[env])
        labels = body_island[env, moving].astype(np.int64)
        labels[labels < 0] = -1 - moving[labels < 0]
        islands, group = np.unique(labels, return_inverse=True)
        frame_load = np.zeros(islands.size, dtype)
        memory = np.zeros_like(frame_load)
        clock = np.full_like(memory, duration[env])
        sleeping = state.asleep[env, moving]
        any_sleep = np.zeros(islands.size, bool)
        all_sleep = np.ones(islands.size, bool)
        np.add.at(frame_load, group, load[env, moving])
        np.add.at(memory, group, state.activity[env, moving])
        np.minimum.at(clock, group, state.quiet_time[env, moving])
        np.logical_or.at(any_sleep, group, sleeping)
        np.logical_and.at(all_sleep, group, sleeping)
        hit = frame_load >= peak[env]
        sustained = memory >= total[env]
        restart = hit | sustained | (any_sleep != all_sleep)
        resting = (memory <= quiet[env]) & ~restart
        clock = np.where(resting, np.minimum(clock + step[env], duration[env]), 0)
        asleep = (all_sleep & ~restart) | (resting & (clock >= duration[env]))
        state.quiet_time[env, moving] = np.where(asleep, duration[env], clock)[group]
        state.asleep[env, moving] = asleep[group]
        single[env, moving] = hit[group]
        accumulated[env, moving] = sustained[group]
        wake[env, moving] = sleeping & ~asleep[group]
        active[env, moving] = ~asleep[group]
    return MemoryResult(state, load, single, accumulated, wake, active)
