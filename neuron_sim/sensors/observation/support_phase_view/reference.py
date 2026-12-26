"""Sampled support phases with independent clocks and debounced edges."""

from typing import NamedTuple

import numpy as np


class SupportPhase(NamedTuple):
    initialized: np.ndarray
    last_time: np.ndarray
    pending: np.ndarray
    pending_time: np.ndarray
    contact: np.ndarray
    support_time: np.ndarray
    air_time: np.ndarray
    last_support: np.ndarray
    period: np.ndarray
    duty_factor: np.ndarray
    cycle_valid: np.ndarray
    touchdown: np.ndarray
    liftoff: np.ndarray


def support_phase_view(
    normal_load, time, high, low, min_duration=0, *, state=None, active=None, sampled=None, reset_ids=()
) -> SupportPhase:
    """Advance an (environment, end) frame. Pass the result back as state.

    Time is scalar, per environment or per end. Limits and minimum dwell are
    scalar or per end. Start airborne at the first sample. A run at or above
    high (at or below low for release) switches on its first sample reaching
    the dwell, without backdating. A sample in the dead band cancels the run.

    Reset rows before the frame. Boolean active (E,) gates the interval ending
    now: paused rows consume the timestamp but accrue no time or events.
    Boolean sampled (E,S) gates load readings only: across gaps clocks keep
    running, holding the previous phase and candidate until the next reading.
    Events are one-frame pulses. Only the current phase timer runs; period,
    duty_factor and cycle_valid retain the last touchdown-to-touchdown result.
    All state arrays match normal_load in shape. Inputs are not modified.
    """
    shape, dtype = normal_load.shape, normal_load.dtype
    if len(shape) != 2 or dtype not in (np.float32, np.float64):
        raise ValueError("expected a float32 or float64 load matrix")
    nenv, ends = shape
    limits = [np.asarray(value, dtype=dtype) for value in (high, low, min_duration)]
    if any(value.shape not in ((), (ends,)) or not np.isfinite(value).all() for value in limits):
        raise ValueError("expected finite scalar or per-end limits")
    high, low, dwell = limits
    if np.any(high <= low) or np.any(dwell < 0):
        raise ValueError("expected high > low and nonnegative min_duration")
    now = np.asarray(time, dtype=dtype)
    if now.shape not in ((), (nenv,), shape) or not np.isfinite(now).all():
        raise ValueError("expected finite scalar, per-environment or per-end time")
    now = np.broadcast_to(now[:, None] if now.ndim == 1 else now, shape)
    active = np.ones(nenv, bool) if active is None else np.asarray(active)
    sampled = np.ones(shape, bool) if sampled is None else np.asarray(sampled)
    if active.shape != (nenv,) or active.dtype != np.bool_ or sampled.shape != shape or sampled.dtype != np.bool_:
        raise ValueError("expected boolean active rows and sampled ends")
    read = active[:, None] & sampled
    if not np.isfinite(normal_load[read]).all():
        raise ValueError("nonfinite load at a sampled end")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError("expected integer reset_ids")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("reset_ids outside batch")

    flags = {'initialized', 'pending', 'contact', 'cycle_valid', 'touchdown', 'liftoff'}
    if state is None:
        state = SupportPhase(*(np.zeros(shape, bool if name in flags else dtype) for name in SupportPhase._fields))
    else:
        for name, value in state._asdict().items():
            if value.shape != shape or value.dtype != (np.bool_ if name in flags else dtype):
                raise ValueError(f"incompatible state field: {name}")
        if ids.size:
            state = SupportPhase(*(value.copy() for value in state))
            for value in state:
                value[ids] = 0

    if np.any(state.initialized & (now < state.last_time)):
        raise ValueError("time moved backwards without reset")
    initialized = state.initialized | read
    last_time = np.where(initialized, now, 0)
    elapsed = np.where(state.initialized & active[:, None], now - state.last_time, 0)
    candidate = np.where(state.contact, normal_load <= low, normal_load >= high)
    pending = np.where(read, candidate, state.pending)
    age = np.where(state.pending & pending, state.pending_time + elapsed, 0)
    switch = read & pending & (age >= dwell)
    pending &= ~switch
    touchdown = switch & ~state.contact
    liftoff = switch & state.contact
    support = np.where(state.contact, state.support_time + elapsed, 0)
    air = np.where(state.contact, 0, state.air_time + elapsed)
    last_support = np.where(liftoff, support, state.last_support)
    duration = last_support + air
    complete = touchdown & (last_support > 0) & (air > 0)
    period = np.where(complete, duration, state.period)
    duty = np.divide(last_support, duration, out=state.duty_factor.copy(), where=complete)
    return SupportPhase(
        initialized, last_time, pending, np.where(pending, age, 0), state.contact ^ switch,
        np.where(liftoff, 0, support), np.where(touchdown, 0, air),
        last_support, period, duty, state.cycle_valid | complete, touchdown, liftoff,
    )
