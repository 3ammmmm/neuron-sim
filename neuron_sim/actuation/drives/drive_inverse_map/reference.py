"""Batched inverse of a speed-dependent piecewise linear drive map."""

from typing import NamedTuple

import numpy as np


class InverseResult(NamedTuple):
    ctrl: np.ndarray
    actuator_force: np.ndarray
    residual: np.ndarray


def _lerp(left, right, fraction):
    return np.where(left == right, left, (1 - fraction) * left + fraction * right)


def run(actuator_velocity, target, previous, speed, command, torque, *, valid=True,
        dt=1, rise=None, fall=None) -> InverseResult:
    """Return applied control, forward torque and signed target minus torque.

    State arrays are (nenv, nu); strictly increasing signed speed (nu, ns)
    and command (nu, nc) axes index torque (nu, ns, nc). All six arrays
    must be finite and share float32 or float64 precision. Speed clamps at
    the outer rows. Boolean valid broadcasts to (nu, nc-1) and enables
    closed command intervals. Previous must belong to an enabled interval.

    Nonnegative rise/fall in control units per second broadcast to previous;
    None leaves that side unrestricted. Within the step's reachable set,
    minimize absolute torque error, then distance to previous (including
    across flat segments), then control. Feed ctrl back as previous.
    """
    dtype = previous.dtype
    fields = actuator_velocity, target, previous, speed, command, torque
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 arrays')
    if previous.ndim != 2 or actuator_velocity.shape != previous.shape or target.shape != previous.shape:
        raise ValueError('expected matching (nenv, nu) state arrays')
    if not all(np.isfinite(field).all() for field in fields):
        raise ValueError('expected finite state and calibration')
    nu = previous.shape[1]
    for axis in (speed, command):
        if (axis.ndim != 2 or axis.shape[0] != nu or axis.shape[1] < 2
                or np.any(axis[:, 1:] <= axis[:, :-1])):
            raise ValueError('expected strictly increasing per-drive axes with at least two knots')
    if torque.shape != (nu, speed.shape[1], command.shape[1]):
        raise ValueError('expected torque shape (nu, ns, nc)')
    start, end = command[:, :-1], command[:, 1:]
    valid = np.broadcast_to(valid, start.shape)
    history = previous[..., None]
    if valid.dtype != np.bool_ or not np.all(np.any(valid & (history >= start) & (history <= end), axis=-1)):
        raise ValueError('expected boolean intervals containing previous control')
    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar dt')

    def bound(rate, sign, outer):
        if rate is None:
            return outer
        rate = np.broadcast_to(np.asarray(rate, dtype=dtype), previous.shape)
        if not np.isfinite(rate).all() or np.any(rate < 0):
            raise ValueError('expected finite nonnegative rates')
        with np.errstate(over='ignore'):
            limit = previous + sign * rate * dt
        if not np.isfinite(limit).all():
            raise ValueError('slew interval overflow')
        return limit[..., None]

    with np.errstate(over='raise', invalid='raise'):
        low = np.maximum(start, bound(fall, -1, start))
        high = np.minimum(end, bound(rise, 1, end))
        legal = valid & (low <= high)
        low, high = np.where(legal, low, start), np.where(legal, high, end)
        velocity = np.clip(actuator_velocity, speed[:, 0], speed[:, -1])
        index = np.count_nonzero(velocity[..., None] > speed[:, 1:-1], axis=-1)
        motor = np.arange(nu)
        base = speed[motor, index]
        weight = (velocity - base) / (speed[motor, index + 1] - base)
        curve = _lerp(torque[motor, index], torque[motor, index + 1], weight[..., None])

        left, right = curve[..., :-1], curve[..., 1:]
        width = end - start
        lower_force = _lerp(left, right, (low - start) / width)
        upper_force = _lerp(left, right, (high - start) / width)
        goal = np.clip(target[..., None], np.minimum(lower_force, upper_force), np.maximum(lower_force, upper_force))
        error = np.where(legal, np.abs(goal - target[..., None]), np.inf)
        best = error == error.min(axis=-1, keepdims=True)
        fraction = np.divide(goal - left, right - left, out=np.zeros_like(left), where=left != right)
        inverse = np.where(goal == lower_force, low, np.where(goal == upper_force, high, _lerp(start, end, fraction)))
        inverse = np.where(left == right, history, inverse)
        candidate = np.clip(inverse, low, high)
        distance = np.where(best, np.abs(candidate - history), np.inf)
        branch = distance.argmin(axis=-1)
        rows = np.arange(len(previous))[:, None]
        ctrl = candidate[rows, motor, branch]
        fraction = (ctrl - start[motor, branch]) / width[motor, branch]
        force = _lerp(curve[rows, motor, branch], curve[rows, motor, branch + 1], fraction)
        return InverseResult(ctrl, force, target - force)
