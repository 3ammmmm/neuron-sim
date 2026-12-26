"""Batched asymmetric control slew limits."""

from typing import NamedTuple

import numpy as np


class SlewResult(NamedTuple):
    ctrl: np.ndarray
    direction: np.ndarray
    history: np.ndarray


def run(previous, target, dt, rise, fall, lower, upper, *, selected=True, enabled=True, reset=False) -> SlewResult:
    """Advance from the last actual control, never the previous target.

    previous and target are (nenv, nu) float32 or float64 arrays of the
    same dtype. Bounds use control units, rise and fall are nonnegative
    magnitudes in control units/s, and dt is a nonnegative scalar in seconds.
    Rates and bounds broadcast to previous and use its precision. They and
    dt must be finite, with lower <= upper, even on inactive slots.

    Boolean selected and reset are scalars or (nenv,); boolean enabled
    broadcasts to previous. Unselected or disabled slots hold previous.
    Active reset replaces the step with zero clipped to the output range.
    Only advancing slots require finite targets and finite in-range previous.
    Invalid values or shapes raise ValueError, including step overflow.

    direction is int8: +1 for a target above the reachable interval, -1
    below, 0 otherwise (including equality, hold and reset). Feed history
    back as previous; it is an independent copy of the applied ctrl.
    """
    previous, target = np.asarray(previous), np.asarray(target)
    dtype = previous.dtype
    if previous.ndim != 2 or target.shape != previous.shape:
        raise ValueError('expected matching (nenv, nu) control arrays')
    if dtype not in (np.float32, np.float64) or target.dtype != dtype:
        raise ValueError('expected matching float32 or float64 controls')

    def mask(value, shape):
        result = np.broadcast_to(value, shape)
        if result.dtype != np.bool_:
            raise ValueError('expected boolean mask')
        return result

    rows = (len(previous),)
    active = mask(selected, rows)[:, None] & mask(enabled, previous.shape)
    restart = active & mask(reset, rows)[:, None]
    advance = active & ~restart
    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar dt')
    rise, fall, lower, upper = (
        np.broadcast_to(np.asarray(value, dtype=dtype), previous.shape) for value in (rise, fall, lower, upper)
    )
    if (not all(np.isfinite(value).all() for value in (rise, fall, lower, upper))
            or np.any(rise < 0) or np.any(fall < 0) or np.any(lower > upper)):
        raise ValueError('expected finite nonnegative rates and finite ordered bounds')
    start, goal = previous[advance], target[advance]
    minimum, maximum = lower[advance], upper[advance]
    if (not np.isfinite(goal).all() or not np.isfinite(start).all()
            or np.any(start < minimum) or np.any(start > maximum)):
        raise ValueError('expected finite target and finite in-range history')

    with np.errstate(over='ignore'):
        low = start - fall[advance] * dt
        high = start + rise[advance] * dt
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError('slew interval overflow')
    low = np.maximum(low, minimum)
    high = np.minimum(high, maximum)
    ctrl = previous.copy()
    ctrl[restart] = np.clip(0, lower[restart], upper[restart])
    ctrl[advance] = np.clip(goal, low, high)
    direction = np.zeros(previous.shape, dtype=np.int8)
    direction[advance] = np.where(goal > high, 1, np.where(goal < low, -1, 0))
    return SlewResult(ctrl, direction, ctrl.copy())
