"""Per-drive squared-current overload reserve."""

from typing import NamedTuple

import numpy as np


class OverloadBudgetResult(NamedTuple):
    current_limit: np.ndarray
    current: np.ndarray
    actuator_force: np.ndarray
    budget: np.ndarray
    limited: np.ndarray


def run(budget, requested_current, dt, rated_current, peak_current, capacity, recovery,
        torque_constant, *, selected=True, enabled=True, reset=False) -> OverloadBudgetResult:
    """Limit a constant signed current (A) and return the next budget (A² s).

    State and request are matching (nenv, nu) float32 or float64 arrays.
    dt (seconds), selected and reset are scalar or (nenv,); other parameters
    broadcast per slot. Above rating spend I² - rated² per second; below it
    restore recovery * (rated² - I²), up to capacity. Zero dt applies only
    the peak limit. limited denotes strict clipping, torque is in N m.

    Unselected or disabled slots bypass limiting and hold state. Otherwise
    reset replaces the step with full reserve and zero current and limit.
    """
    budget, requested = map(np.asarray, (budget, requested_current))
    shape, dtype = budget.shape, budget.dtype
    if budget.ndim != 2 or requested.shape != shape:
        raise ValueError('expected matching (nenv, nu) arrays')
    if dtype not in (np.float32, np.float64) or requested.dtype != dtype:
        raise ValueError('expected matching float32 or float64 arrays')

    def mask(value, size):
        array = np.broadcast_to(value, size)
        if array.dtype != np.bool_:
            raise ValueError('expected boolean mask')
        return array

    rows = shape[:1]
    active = mask(selected, rows)[:, None] & mask(enabled, shape)
    restart = active & mask(reset, rows)[:, None]
    advance = active & ~restart
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), rows)[:, None]
    if not np.isfinite(dt).all() or np.any(dt < 0):
        raise ValueError('expected finite nonnegative dt')

    def parameter(value):
        array = np.asarray(value, dtype=dtype)
        if not np.isfinite(array).all() or np.any(array < 0):
            raise ValueError('expected finite nonnegative drive parameters')
        return np.broadcast_to(array, shape)

    rated, peak, capacity, recovery, torque_constant = map(
        parameter, (rated_current, peak_current, capacity, recovery, torque_constant))
    if np.any(peak < rated):
        raise ValueError('peak current must not be below rated current')
    start = np.where(advance, budget, 0)
    command = np.where(advance, requested, 0)
    if not np.isfinite(command).all() or not np.all((start >= 0) & (start <= capacity)):
        raise ValueError('expected finite current and budget within capacity on advancing slots')

    allowance = np.divide(start, dt, out=np.full_like(start, np.inf), where=dt > 0)
    sustainable = np.sqrt(np.square(rated) + allowance)
    limit = np.minimum(peak, sustainable)
    actual = np.clip(command, -limit, limit)
    excess = np.square(actual) - np.square(rated)
    updated = start - dt * np.where(excess < 0, recovery * excess, excess)
    exhausted = (np.abs(actual) >= sustainable) & (np.abs(actual) > rated)
    remaining = np.where(exhausted, 0, np.clip(updated, 0, capacity))
    current = np.where(active, actual, requested)
    return OverloadBudgetResult(
        np.where(active, np.where(restart, 0, limit), np.inf), current, current * torque_constant,
        np.where(advance, remaining, np.where(restart, capacity, budget)), np.abs(command) > limit)
