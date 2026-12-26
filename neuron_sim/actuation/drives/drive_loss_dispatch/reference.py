"""Minimum-loss dispatch on a shared shaft with unit moment arms."""

from typing import NamedTuple

import numpy as np


class DispatchResult(NamedTuple):
    drive_torque: np.ndarray
    total_loss: np.ndarray
    delivered: np.ndarray
    unmet: np.ndarray


def run(load, velocity, torque_knots, loss_knots, drive_efficiency, regen_efficiency, lower, upper, enabled):
    """Dispatch signed motor torques for one load and shaft velocity per environment.

    Load and velocity are (nenv,) of matching float32/64 type. Each row of
    (nu, nknot) tables gives signed torque (including zero) and internal loss
    power at the operating speed, linearly interpolated. Limits must bracket
    zero within the table. Limits, efficiencies and boolean enables broadcast
    to (nenv, nu). Disabled drives incur no loss, even at idle.

    Loss includes transmission dissipation and must be convex in delivered
    torque. Start at each drive's minimum nearest zero. Moving only toward
    the requested load suffices by convexity. Fill cheapest segments first,
    breaking ties by drive index then distance from that minimum. Unreachable
    loads saturate; unmet is requested minus actual signed load.
    """
    load, velocity = map(np.asarray, (load, velocity))
    dtype = load.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise ValueError('expected matching float32 or float64 load and velocity')
    if load.ndim != 1 or velocity.shape != load.shape or not np.all(np.isfinite([load, velocity])):
        raise ValueError('expected finite load and velocity vectors')

    def numeric(value):
        array = np.asarray(value)
        if array.dtype.kind not in 'fiu':
            raise ValueError('expected real parameters')
        array = array.astype(dtype, copy=False)
        if not np.isfinite(array).all():
            raise ValueError('expected finite parameters')
        return array

    knots, losses = map(numeric, (torque_knots, loss_knots))
    if knots.ndim != 2 or knots.shape != losses.shape or knots.shape[1] < 2:
        raise ValueError('expected matching drive by knot tables')
    width = np.diff(knots)
    if np.any(width <= 0) or not (knots == 0).any(axis=1).all() or np.any(losses < 0):
        raise ValueError('expected increasing knots including zero and nonnegative losses')
    slope = np.diff(losses) / width
    if np.any(np.diff(slope) < 0):
        raise ValueError('nonconvex drive loss')

    shape = (load.size, knots.shape[0])
    enabled = np.broadcast_to(enabled, shape)
    if enabled.dtype != np.bool_:
        raise ValueError('expected boolean enables')
    low, high = (np.broadcast_to(numeric(value), shape) for value in (lower, upper))
    if np.any((low > 0) | (high < 0) | (low < knots[:, 0]) | (high > knots[:, -1])):
        raise ValueError('torque limits must bracket zero inside the table')

    def efficiency(value):
        array = numeric(value)
        if np.any(array <= 0) or np.any(np.asarray(value) > 1):
            raise ValueError('efficiencies must be in (0, 1]')
        return np.broadcast_to(array, shape)

    drive, regen = map(efficiency, (drive_efficiency, regen_efficiency))

    speed = velocity[:, None, None]
    positive = knots[:, :-1] >= 0
    motoring = positive == (speed > 0)
    ratio = np.where(speed == 0, 1, np.where(motoring, drive[..., None], 1 / regen[..., None]))
    marginal = (slope + speed * (1 - ratio)) / ratio
    if np.any(np.diff(marginal, axis=2) < 0):
        raise ValueError('nonconvex load-side loss')

    bounds = np.where(enabled[..., None], np.clip(knots, low[..., None], high[..., None]), 0)
    left, right = bounds[..., :-1], bounds[..., 1:]
    neutral = np.where(positive, left, right)
    minimum = np.where(marginal < 0, right, np.where(marginal > 0, left, neutral))
    base = ((minimum - neutral) * ratio).sum(axis=(1, 2))
    delta = load - base
    forward = delta[:, None, None] >= 0
    end = np.where(forward, right, left)
    capacity = abs(end - minimum) * ratio

    def orient(segments):
        return np.where(forward, segments, segments[..., ::-1])

    flat = (load.size, slope.size)
    order = np.argsort(orient(abs(marginal)).reshape(flat), axis=1, kind='stable')
    ordered = np.take_along_axis(orient(capacity).reshape(flat), order, axis=1)
    cumulative = np.cumsum(ordered, axis=1)
    before = np.zeros_like(cumulative)
    np.put_along_axis(before, order[:, 1:], cumulative[:, :-1], axis=1)
    remaining = abs(delta[:, None, None]) - orient(before.reshape(capacity.shape))
    step = np.clip(remaining, 0, capacity) / ratio
    point = np.where(remaining >= capacity, end, minimum + np.where(forward, step, -step))
    point = np.clip(point, left, right)
    torque = np.where(point > neutral, point, 0).max(axis=2) + np.where(point < neutral, point, 0).min(axis=2)

    index = np.minimum((torque[..., None] >= knots[:, 1:]).sum(axis=2), slope.shape[1] - 1)
    rows = np.arange(shape[1])
    factor = np.take_along_axis(ratio, index[..., None], axis=2)[..., 0]
    delivered = (torque * factor).sum(axis=1)
    anchor = index + (torque - knots[rows, index] > knots[rows, index + 1] - torque)
    internal = losses[rows, anchor] + slope[rows, index] * (torque - knots[rows, anchor])
    loss = internal + velocity[:, None] * torque * (1 - factor)
    return DispatchResult(torque, np.where(enabled, loss, 0).sum(axis=1), delivered, load - delivered)
