"""Batched, rate-limited allocation with a quadratic cost on force changes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


class SmoothAllocationResult(NamedTuple):
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    unmet: np.ndarray
    history: np.ndarray


def _mv(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def _allocate(hessian, rhs, previous, lower, upper, rounds):
    force = np.clip(previous, lower, upper)
    axes = np.arange(force.shape[1])
    locked = lower == upper
    active = locked.copy()
    for _ in range(rounds):
        fixed = np.where(active, force, 0)
        matrix = np.where(active[:, :, None] | active[:, None, :], 0, hessian)
        matrix[:, axes, axes] += active
        factor, failed = _chol.factor(matrix)
        if failed.any():
            raise ValueError('allocation lost positive definiteness')
        trial = fixed + _chol.solve(factor, np.where(active, 0, rhs - _mv(hessian, fixed)))

        endpoint = np.clip(trial, lower, upper)
        fraction = np.full_like(force, np.inf)
        np.divide(endpoint - force, trial - force, out=fraction, where=trial != endpoint)
        first = fraction.min(axis=1, keepdims=True)
        hit = np.isfinite(first)
        block = hit & (axes == fraction.argmin(axis=1, keepdims=True))
        moved = np.clip(force + np.minimum(first, 1) * (trial - force), lower, upper)
        force = np.where(hit & ~block, moved, endpoint)

        gradient = _mv(hessian, force) - rhs
        gain = np.where(force == lower, -gradient, gradient)
        gain = np.where(active & ~locked & ~hit, gain, 0)
        release = (gain > 0) & (axes == gain.argmax(axis=1, keepdims=True))
        active = (active | block) & ~release
    return force


def run(target, actuator_moment, previous, dt, lower, upper, rise, fall, *, derate=1, available=True,
        weight=1, change_weight=1, tracking_weight=1, rounds=None) -> SmoothAllocationResult:
    """Minimize sum(tracking_weight * (J.T @ f - target)**2) plus
    sum(weight * f**2 + change_weight * (f - previous)**2).

    target (nenv, nv), J (nenv, nu, nv) and previous actual force (nenv, nu)
    share float32 or float64 precision. Tracking weights broadcast to target;
    all axis parameters broadcast to previous. Costs are nonnegative with
    positive total effort + change weight per axis. dt is in seconds.

    Scale the zero-containing force range by derate in [0, 1], then clip
    both endpoints of the fall/rise window to it. A sudden capacity loss
    overrides slew; unavailable axes commit zero even on a zero-length step.
    Starting at feasible history, block the first bound on the way to the
    face optimum or release the largest wrong-sign multiplier (ties by axis).
    Return the feasible iterate after rounds (default 4*nu+1), its generalized
    force, target minus delivered force, and independent next-step history.
    """
    target, moment, previous = map(np.asarray, (target, actuator_moment, previous))
    dtype = target.dtype
    if dtype not in (np.float32, np.float64) or moment.dtype != dtype or previous.dtype != dtype:
        raise ValueError('expected matching float32 or float64 arrays')
    if moment.ndim != 3 or moment.shape[::2] != target.shape or moment.shape[:2] != previous.shape:
        raise ValueError('inconsistent target, actuator_moment or previous shape')
    nu = previous.shape[1]
    if rounds is None:
        rounds = 4 * nu + 1
    if isinstance(rounds, bool) or not isinstance(rounds, (int, np.integer)) or rounds < 0:
        raise ValueError('expected a nonnegative integer round count')
    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar dt')
    available = np.broadcast_to(available, previous.shape)
    if available.dtype != np.bool_:
        raise ValueError('expected boolean availability')
    moment = np.where(available[..., None], moment, 0)
    previous = np.where(available, previous, 0)
    tracking = np.broadcast_to(np.asarray(tracking_weight, dtype=dtype), target.shape)
    lower, upper, rise, fall, derate, weight, change = (
        np.where(available, np.broadcast_to(np.asarray(value, dtype=dtype), previous.shape), default)
        for value, default in ((lower, 0), (upper, 0), (rise, 0), (fall, 0),
                               (derate, 0), (weight, 1), (change_weight, 0))
    )
    values = (target, moment, previous, tracking, lower, upper, rise, fall, derate, weight, change)
    if not all(np.isfinite(value).all() for value in values):
        raise ValueError('expected finite inputs on available axes')
    if np.any((lower > 0) | (upper < 0) | (rise < 0) | (fall < 0) | (derate < 0) | (derate > 1)):
        raise ValueError('invalid force limits, rates or derating')
    if np.any(tracking < 0) or np.any((weight < 0) | (change < 0) | ((weight == 0) & (change == 0))):
        raise ValueError('invalid allocation weights')

    with np.errstate(over='raise', invalid='raise'):
        minimum, maximum = lower * derate, upper * derate
        low = np.clip(previous - fall * dt, minimum, maximum)
        high = np.clip(previous + rise * dt, minimum, maximum)
        weighted = moment * tracking[:, None, :]
        hessian = weighted @ moment.swapaxes(1, 2)
        axes = np.arange(nu)
        hessian[:, axes, axes] += weight + change
        rhs = _mv(weighted, target) + change * previous
        force = _allocate(hessian, rhs, previous, low, high, rounds) if nu else previous
        actual = _mv(moment.swapaxes(1, 2), force)
        return SmoothAllocationResult(force, actual, target - actual, force.copy())
