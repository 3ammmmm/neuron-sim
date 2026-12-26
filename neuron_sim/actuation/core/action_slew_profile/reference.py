"""Batched action shaping at independent control instants."""

from typing import NamedTuple

import numpy as np

AMPLITUDE = 1
RATE = 2
ACCELERATION = 4
# Not a stage bit: the whole row was held because its command or history is not finite.
HELD = 8


class SlewResult(NamedTuple):
    ctrl: np.ndarray
    flags: np.ndarray
    history: np.ndarray
    previous_dt: np.ndarray


def run(ctrl, dt, history, previous_dt, ctrlrange, max_rate, max_accel, *, active=None, reset_ids=()) -> SlewResult:
    """Shape a float32/64 (nenv, nu) command without modifying inputs.

    history holds (nenv, 2, nu) executed actions, oldest first. previous_dt
    is their separation; zero means start from rest. Initialize both to zero
    and carry both outputs forward. Reset rows are cleared before processing.
    Paused rows hold the latest action with zero flags and do not advance.
    dt is the actual elapsed time since the last execution, including any
    skipped control ticks, supplied by the caller for each active row.

    ctrlrange has shape (nu, 2); nonnegative rate and acceleration limits
    broadcast to (nenv, nu). The allowed change in rate is max_accel * dt.
    Project onto the acceleration, rate and amplitude intervals in that order.
    For intersecting intervals this clips to their intersection; on conflict
    the higher priority (later) interval wins at its nearest endpoint.
    Each uint8 flag bit indicates a stage that changed its input, not a tie:
    ACCELERATION (4), RATE (2), AMPLITUDE (1). A flag of zero means the row
    ran and no stage changed the command (a paused row also reports zero).

    An active row whose command, or whose history after its reset, is not
    finite is held like a paused row: its latest action, history and
    previous_dt pass through and every flag of the row is HELD (8), which is
    never combined with a stage bit. The other rows run; the kernel's bind
    applies the same rule, so every device gives the same rows.
    """
    if ctrl.ndim != 2 or ctrl.dtype not in (np.float32, np.float64):
        raise ValueError("ctrl must be a float32 or float64 frame")
    nenv, nu = ctrl.shape
    if history.shape != (nenv, 2, nu) or history.dtype != ctrl.dtype:
        raise ValueError("history must contain two actions per environment in ctrl precision")
    dt = np.asarray(dt, dtype=ctrl.dtype)
    previous_dt = np.asarray(previous_dt, dtype=ctrl.dtype)
    if dt.shape != (nenv,) or previous_dt.shape != (nenv,):
        raise ValueError("dt and previous_dt must be per-environment vectors")
    active = np.ones(nenv, dtype=bool) if active is None else np.asarray(active)
    if active.shape != (nenv,) or active.dtype != np.bool_:
        raise ValueError("active must be a boolean vector per batch")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("reset_ids must be a one-dimensional integer sequence")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("reset_ids outside batch")
    ids = ids.astype(np.intp, copy=False)
    bounds = np.asarray(ctrlrange, dtype=ctrl.dtype)
    if (
        bounds.shape != (nu, 2)
        or not np.all(bounds[:, 0] <= bounds[:, 1])
        or np.any(bounds[:, 0] == np.inf)
        or np.any(bounds[:, 1] == -np.inf)
    ):
        raise ValueError("ctrlrange must contain ordered bounds per actuator")
    rate, accel = (np.broadcast_to(np.asarray(limit, dtype=ctrl.dtype), ctrl.shape) for limit in (max_rate, max_accel))
    if not np.all(rate >= 0) or not np.all(accel >= 0):
        raise ValueError("rate and acceleration limits must be nonnegative")

    records = history.copy()
    intervals = previous_dt.copy()
    records[ids] = 0
    intervals[ids] = 0
    elapsed = dt[active]
    if not np.all(np.isfinite(elapsed) & (elapsed > 0)) or not np.all(np.isfinite(intervals) & (intervals >= 0)):
        raise ValueError("active dt must be positive and previous_dt nonnegative, both finite")
    # An active row with a non-finite command or history is held like a paused row; the rest of the batch runs.
    finite = np.isfinite(ctrl).all(axis=1) & np.isfinite(records).all(axis=(1, 2))
    held = active & ~finite
    active = active & finite
    elapsed = dt[active, None]
    command = ctrl[active]

    last = records[active, 1]
    prior = intervals[active, None]
    velocity = np.divide(last - records[active, 0], prior, out=np.zeros_like(last), where=prior > 0)
    change = accel[active] * elapsed
    smooth = np.clip(command, last + (velocity - change) * elapsed, last + (velocity + change) * elapsed)
    travel = rate[active] * elapsed
    limited = np.clip(smooth, last - travel, last + travel)
    executed = np.clip(limited, *bounds.T)

    flags = np.zeros(ctrl.shape, dtype=np.uint8)
    flags[active] = (command != smooth) * ACCELERATION | (smooth != limited) * RATE | (limited != executed) * AMPLITUDE
    flags[held] = HELD
    records[active, 0] = last
    records[active, 1] = executed
    intervals[active] = dt[active]
    return SlewResult(records[:, 1].copy(), flags, records, intervals)
