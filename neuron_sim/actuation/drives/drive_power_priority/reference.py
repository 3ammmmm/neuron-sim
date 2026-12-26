"""Priority reservations and capped redistribution on independent supplies."""

from typing import NamedTuple

import numpy as np


class PriorityPowerResult(NamedTuple):
    actuator_velocity: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    requested_power: np.ndarray
    allocated_power: np.ndarray
    unmet_power: np.ndarray
    group_used: np.ndarray


def _share(limit, weight, budget):
    """Freeze saturated members; each nonfinal pass removes at least one."""
    pending = limit > 0
    for _ in range(limit.shape[1]):
        remaining = np.maximum(budget - np.where(pending, 0, limit).sum(axis=1), 0)
        total = np.where(pending, weight, 0).sum(axis=1, keepdims=True)
        fraction = np.divide(weight, total, out=np.zeros_like(weight), where=pending)
        share = fraction * remaining[:, None]
        pending &= share < limit
    return np.where(pending, share, limit)


def _allocate(request, cap, minimum, priority, weight, budget):
    limit = np.minimum(request, cap)
    floor = np.minimum(minimum, limit)
    levels = np.sort(priority, axis=1)[:, ::-1]
    reserved = np.zeros_like(request)
    partial = np.zeros_like(request)
    remaining = budget
    for column in range(levels.shape[1]):
        level = levels[:, column]
        tier = priority == level[:, None]
        if column:
            tier &= (level != levels[:, column - 1])[:, None]
        need = np.where(tier, floor, 0)
        total = need.sum(axis=1)
        fits = total <= remaining
        reserved += np.where(fits[:, None], need, 0)
        partial += np.where((~fits & (remaining > 0))[:, None], need, 0)
        remaining = np.maximum(remaining - total, 0)

    available = np.maximum(budget - reserved.sum(axis=1), 0)
    reserved += _share(partial, weight, available)
    extra = _share(limit - reserved, request - reserved, remaining)
    return np.where((budget >= limit.sum(axis=1))[:, None], limit, np.minimum(limit, reserved + extra))


def run(actuator_moment, qvel, candidate_force, group_slots, drive_budget, minimum_power, priority,
        weight=1, power_limit=np.inf, drive_efficiency=1, enabled=True) -> PriorityPowerResult:
    """Allocate electrical watts for positive shaft work at the current velocity.

    Moment (env, actuator, dof), qvel (env, dof) and candidate output force
    (env, actuator) share float32 or float64. Each actuator may appear once
    in integer group_slots (group, slot), padded by -1. Budget broadcasts to
    (env, group); other parameters broadcast to (env, actuator).

    Larger integer priorities reserve first, up to actual need and power
    limit. Positive weights split a short tier. Surplus follows remaining
    uncapped demand across all tiers, recycling shares above member limits.
    Unmet watts include cap losses. Braking and stall keep the candidate
    without drawing or crediting supply; disabled/unlisted channels are zero.
    """
    moment, speed, candidate = map(np.asarray, (actuator_moment, qvel, candidate_force))
    dtype = speed.dtype
    if dtype not in (np.float32, np.float64) or moment.dtype != dtype or candidate.dtype != dtype:
        raise ValueError('expected matching float32 or float64 state')
    nenv, nu, nv = moment.shape
    if speed.shape != (nenv, nv) or candidate.shape != (nenv, nu):
        raise ValueError('inconsistent state shapes')
    slots = np.asarray(group_slots)
    if slots.ndim != 2 or slots.dtype.kind not in 'iu' or np.any(slots < -1) or np.any(slots >= nu):
        raise ValueError('expected actuator indices or -1')
    members = slots[slots >= 0]
    if np.unique(members).size != members.size:
        raise ValueError('duplicate actuator')

    def parameter(value, shape):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(array) & (array >= 0)):
            raise ValueError('expected finite nonnegative parameter')
        return array

    budget = parameter(drive_budget, (nenv, len(slots)))
    minimum, weight, efficiency = (parameter(value, candidate.shape) for value in
                                   (minimum_power, weight, drive_efficiency))
    cap = np.broadcast_to(np.asarray(power_limit, dtype=dtype), candidate.shape)
    if not np.all(cap >= 0) or np.any(weight == 0) or np.any((efficiency == 0) | (efficiency > 1)):
        raise ValueError('expected nonnegative limits, positive weights and efficiency in (0, 1]')
    priority = np.broadcast_to(priority, candidate.shape)
    enabled = np.broadcast_to(enabled, candidate.shape)
    if priority.dtype.kind not in 'iu' or enabled.dtype != np.bool_:
        raise ValueError('expected integer priority and boolean enabled')
    active = np.zeros_like(enabled)
    active[:, members] = enabled[:, members]
    moment = np.where(active[..., None], moment, 0)
    force = np.where(active, candidate, 0)
    if not all(np.isfinite(array).all() for array in (moment, speed, force)):
        raise ValueError('nonfinite active state')
    velocity = (moment @ speed[..., None])[..., 0]
    request = np.maximum(velocity * force, 0) / efficiency
    allocated = np.zeros_like(request)
    used = np.zeros_like(budget)
    for group, row in enumerate(slots):
        index = row[row >= 0]
        if index.size:
            power = _allocate(request[:, index], cap[:, index], minimum[:, index], priority[:, index],
                              weight[:, index], budget[:, group])
            allocated[:, index] = power
            used[:, group] = power.sum(axis=1)
    np.divide(allocated * efficiency, velocity, out=force, where=allocated < request)
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return PriorityPowerResult(velocity, force, load, request, allocated, request - allocated, used)
