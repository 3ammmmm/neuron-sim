"""Weighted current projection for groups of motor windings."""

from typing import NamedTuple

import numpy as np


class SharedCurrentResult(NamedTuple):
    current: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    group_load: np.ndarray
    group_limited: np.ndarray
    limited: np.ndarray


def _load(current):
    return np.sum(current**2, axis=1)


def _project(target, lower, upper, weight, budget):
    """Bracket the dual variable by exponent, then bisect within one octave."""
    minimum = np.clip(0, lower, upper)
    floor = _load(minimum)
    if np.any(floor > budget):
        raise ValueError('infeasible group current budget')
    result = np.clip(target, lower, upper)
    limited = _load(result) > budget
    result[budget == floor] = minimum[budget == floor]
    tight = limited & (budget > floor)
    if not tight.any():
        return result, limited

    goal, low, high, cost = (value[tight] for value in (target, lower, upper, weight))
    limit = budget[tight]

    def trial(multiplier):
        return np.clip(goal * (cost / (cost + multiplier[:, None])), low, high)

    info = np.finfo(target.dtype)
    left = np.full(limit.shape, info.minexp, dtype=int)
    right = np.full(limit.shape, info.maxexp - 1, dtype=int)
    unit = np.ones_like(limit)
    for _ in range(info.nexp):
        mid = (left + right) // 2
        fits = _load(trial(np.ldexp(unit, mid))) <= limit
        left = np.where(fits, left, mid)
        right = np.where(fits, mid, right)
    lower_dual, upper_dual = np.ldexp(unit, left), np.ldexp(unit, right)
    if np.any(_load(trial(upper_dual)) > limit):
        raise ValueError('current multiplier out of range')
    for _ in range(info.nmant + 2):
        middle = lower_dual + (upper_dual - lower_dual) / 2
        fits = _load(trial(middle)) <= limit
        lower_dual = np.where(fits, lower_dual, middle)
        upper_dual = np.where(fits, middle, upper_dual)
    result[tight] = trial(upper_dual)
    return result, limited


def run(actuator_moment, target, lower, upper, weight, torque_constant, group_slots, budget, enabled=True):
    """Minimize sum(weight * (current - target)**2) subject to box and group limits.

    Moment (nenv, nu, nv) and target (nenv, nu) share float32 or float64.
    Signed current bounds, positive weights, torque constants and boolean
    enabled broadcast to target. Integer group_slots (ngroup, nslot) lists
    each channel at most once, with -1 padding. Disabled or unlisted channels
    ignore their inputs, deliver zero and never report limiting.

    Budget broadcasts to (nenv, ngroup) in A². Load is the sum of actual
    squared currents. Reject the batch if even the nearest-to-zero currents
    exceed budget. Only strict excess after box clipping sets group_limited;
    limited marks individual unmet requests, including box clipping.
    """
    moment, target = map(np.asarray, (actuator_moment, target))
    nenv, nu, _ = moment.shape
    dtype = target.dtype
    if target.shape != (nenv, nu) or dtype not in (np.float32, np.float64) or moment.dtype != dtype:
        raise ValueError('expected matching float32 or float64 transmission and current arrays')
    slots = np.asarray(group_slots)
    if slots.ndim != 2 or slots.dtype.kind not in 'iu' or np.any(slots < -1) or np.any(slots >= nu):
        raise ValueError('invalid group slots')
    members = slots[slots >= 0]
    if np.unique(members).size != members.size:
        raise ValueError('duplicate group member')
    active = np.zeros(target.shape, dtype=bool)
    active[:, members] = True
    enabled = np.broadcast_to(enabled, target.shape)
    if enabled.dtype != np.bool_:
        raise ValueError('expected boolean enabled')
    active &= enabled

    def channel(value, default=0):
        return np.where(active, np.broadcast_to(np.asarray(value, dtype=dtype), target.shape), default)

    moment = np.where(active[..., None], moment, 0)
    target, lower, upper = map(channel, (target, lower, upper))
    weight, torque_constant = channel(weight, 1), channel(torque_constant)
    budget = np.broadcast_to(np.asarray(budget, dtype=dtype), (nenv, len(slots)))
    if not all(np.isfinite(value).all() for value in (moment, target, lower, upper, weight, torque_constant, budget)):
        raise ValueError('expected finite inputs')
    if np.any(lower > upper) or np.any(weight <= 0) or np.any(budget < 0):
        raise ValueError('expected ordered bounds, positive weights and nonnegative budgets')

    current = np.zeros_like(target)
    load = np.zeros_like(budget)
    limited = np.zeros(budget.shape, dtype=bool)
    for group, row in enumerate(slots):
        ids = row[row >= 0]
        actual, limited[:, group] = _project(target[:, ids], lower[:, ids], upper[:, ids],
                                             weight[:, ids], budget[:, group])
        current[:, ids] = actual
        load[:, group] = _load(actual)
    force = torque_constant * current
    generalized = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return SharedCurrentResult(current, force, generalized, load, limited, current != target)
