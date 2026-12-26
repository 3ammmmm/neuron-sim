"""Project actuator force requests onto slew and shared power limits."""

from typing import NamedTuple

import numpy as np


class JointLimitResult(NamedTuple):
    actuator_velocity: np.ndarray
    actuator_force: np.ndarray
    history: np.ndarray
    qfrc_actuator: np.ndarray
    shaft_power: np.ndarray
    drive_used: np.ndarray
    regen_used: np.ndarray


def _project(target, minimum, maximum, speed, budget):
    """Solve sum(speed * clip(target - lambda * speed, min, max)) <= budget.

    Locate the two consecutive clipping events bracketing the budget.
    Between them the force vector is affine in lambda, so bisect directly
    in force space, keeping the feasible endpoint even at finite precision.
    """
    floor = (speed * minimum).sum(axis=1)
    if np.any(floor > budget):
        raise ValueError('infeasible power budget within slew interval')
    demand = (speed * maximum).sum(axis=1)
    tight = (demand > budget) & (budget > floor)
    result = np.where((budget <= floor)[:, None], minimum, maximum)
    if not tight.any():
        return result

    weight = speed[tight]
    goal, low, high = target[tight], minimum[tight], maximum[tight]
    limit = budget[tight, None]
    breaks = np.sort(np.concatenate([
        np.divide(goal - bound, weight, out=np.zeros_like(goal), where=high > low) for bound in (high, low)
    ], axis=1))
    left = np.full(limit.shape, -1, dtype=int)
    right = np.full(limit.shape, breaks.shape[1], dtype=int)
    for _ in range(breaks.shape[1].bit_length()):
        mid = np.maximum((left + right) // 2, 0)
        multiplier = np.take_along_axis(breaks, mid, axis=1)
        trial = np.clip(goal - multiplier * weight, low, high)
        fits = (weight * trial).sum(axis=1, keepdims=True) <= limit
        low = np.where(fits, trial, low)
        high = np.where(fits, high, trial)
        left = np.where(fits, left, mid)
        right = np.where(fits, mid, right)

    for _ in range(np.finfo(goal.dtype).nmant + 8):
        trial = low + (high - low) / 2
        usage = (weight * trial).sum(axis=1, keepdims=True)
        low = np.where(usage <= limit, trial, low)
        high = np.where(usage >= limit, trial, high)
    result[tight] = low
    return result


def run(actuator_moment, qvel, previous, target, dt, rise, fall, group_slots, drive_budget, regen_budget):
    """Return the feasible force nearest to target in squared Euclidean distance.

    Moment (nenv, nu, nv), qvel (nenv, nv), previous actual force and target
    (nenv, nu) share float32 or float64 precision. Nonnegative rise and fall
    broadcast to force units per second; dt is a nonnegative scalar in seconds.
    Each actuator occurs once in integer group_slots (ngroup, nslot), padded
    with -1. Nonnegative budgets broadcast to (nenv, ngroup) and bound the
    sums of positive and negative power magnitudes independently.

    The closest point never crosses zero from the rate-clipped request:
    doing so costs more error and cannot save more power than stopping at
    zero. Thus each moving channel belongs to at most one budget. Its least
    required magnitude is the distance from zero to the slew interval.
    If any group cannot fund these minima, reject the batch with ValueError
    without modifying inputs. Otherwise feed history back as previous.
    """
    moment, qvel, previous, target = map(np.asarray, (actuator_moment, qvel, previous, target))
    nenv, nu, nv = moment.shape
    dtype = moment.dtype
    if qvel.shape != (nenv, nv) or previous.shape != (nenv, nu) or target.shape != previous.shape:
        raise ValueError('inconsistent transmission or force shape')
    if dtype not in (np.float32, np.float64) or any(value.dtype != dtype for value in (qvel, previous, target)):
        raise ValueError('expected matching float32 or float64 arrays')
    if not all(np.isfinite(value).all() for value in (moment, qvel, previous, target)):
        raise ValueError('expected finite transmission and forces')
    slots = np.asarray(group_slots)
    if (slots.ndim != 2 or slots.dtype.kind not in 'iu' or np.any(slots < -1)
            or not np.array_equal(np.sort(slots[slots >= 0]), np.arange(nu))):
        raise ValueError('group slots must partition actuators with -1 padding')

    def nonnegative(value, shape):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.isfinite(array).all() or np.any(array < 0):
            raise ValueError('expected finite nonnegative time, rates and budgets')
        return array

    dt = nonnegative(dt, ())
    lower = previous - dt * nonnegative(fall, previous.shape)
    upper = previous + dt * nonnegative(rise, previous.shape)
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError('slew interval overflow')
    shape = (nenv, len(slots))
    drive, regen = nonnegative(drive_budget, shape), nonnegative(regen_budget, shape)
    velocity = (moment @ qvel[..., None])[..., 0]
    force = np.clip(target, lower, upper)
    minimum = np.abs(np.clip(0, lower, upper))
    drive_used, regen_used = np.zeros_like(drive), np.zeros_like(regen)
    for group, row in enumerate(slots):
        ids = row[row >= 0]
        requested = force[:, ids]
        sign = np.sign(requested)
        signed_speed = sign * velocity[:, ids]
        actual = requested
        for direction, budget in ((1, drive), (-1, regen)):
            speed = np.maximum(direction * signed_speed, 0)
            maximum = np.where(speed > 0, np.abs(requested), minimum[:, ids])
            magnitude = _project(sign * target[:, ids], minimum[:, ids], maximum, speed, budget[:, group])
            actual = np.where(speed > 0, sign * magnitude, actual)
        force[:, ids] = actual
        power = actual * velocity[:, ids]
        drive_used[:, group] = np.maximum(power, 0).sum(axis=1)
        regen_used[:, group] = np.maximum(-power, 0).sum(axis=1)
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return JointLimitResult(velocity, force, force.copy(), load, velocity * force, drive_used, regen_used)
