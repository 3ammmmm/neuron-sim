"""Timestamped actuator controls and drive response."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.core.actuator_second_order import reference as actuator_second_order
from neuron_sim.actuation.drives.drive_lag import reference as drive_lag


class History(NamedTuple):
    time: np.ndarray
    ctrl: np.ndarray
    cursor: np.ndarray
    length: np.ndarray


class DriveResult(NamedTuple):
    history: History
    delayed_ctrl: np.ndarray
    act: np.ndarray
    act_dot: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray


def _sample(history, time, ctrl, delay, linear, reset):
    nenv, nu = ctrl.shape
    times, values, cursor, length = history
    if times.ndim != 2 or times.shape[0] != nenv or not times.shape[1] or values.shape != (*times.shape, nu):
        raise ValueError('expected time and ctrl rings with matching positive capacity')
    capacity = times.shape[1]
    if times.dtype != ctrl.dtype or values.dtype != ctrl.dtype:
        raise ValueError('history must match ctrl precision')
    for indices, limit in ((cursor, capacity - 1), (length, capacity)):
        if (indices.shape != (nenv,) or indices.dtype.kind not in 'iu'
                or np.any(indices < 0) or np.any(indices > limit)):
            raise ValueError('invalid history cursor or length')

    times, values = times.copy(), values.copy()
    cursor, length = cursor.astype(np.intp), length.astype(np.intp)
    rows = np.arange(nenv)
    latest = times[rows, cursor - 1]
    restart = reset | ((length > 0) & (time < latest))
    times[restart] = 0
    values[restart] = 0
    cursor[restart] = length[restart] = 0
    replace = (length > 0) & (time == latest)
    slot = (cursor - replace) % capacity
    times[rows, slot] = time
    values[rows, slot] = ctrl
    cursor = (slot + 1) % capacity
    length = np.minimum(length + ~replace, capacity)

    query = time[:, None] - delay
    delayed = np.empty_like(ctrl)
    drives = np.arange(nu)
    for row in rows:
        slots = (cursor[row] - length[row] + np.arange(length[row])) % capacity
        stamps = times[row, slots]
        right = np.searchsorted(stamps, query[row], side='right')
        left = np.maximum(right - 1, 0)
        delayed[row] = values[row, slots[left], drives]
        blend = linear[row] & (right < length[row]) & (query[row] > stamps[left])
        low, high = left[blend], right[blend]
        weight = (query[row, blend] - stamps[low]) / (stamps[high] - stamps[low])
        upper = values[row, slots[high], drives[blend]]
        delayed[row, blend] += weight * (upper - delayed[row, blend])
    return History(times, values, cursor, length), delayed, restart


def run(history, time, ctrl, delay, timestep, act, act_dot, actrange, gain, bias, actuator_moment,
        *, linear, second_order, tau_rise, tau_release, ctrlrange, omega, damping, enabled=True, reset=False):
    """Record one frame, query time-delay, then hold that target for scalar timestep.

    Start History with zeros: time (nenv, capacity), ctrl (nenv, capacity, nu),
    next-write cursor and valid length (nenv,). Carry history, act and act_dot
    forward. Repeated timestamps replace the newest sample; reset or backward
    time starts a new history and activation in that row. Before the oldest
    sample use its value. Inputs are not modified.

    time and reset broadcast to (nenv,); delay, linear (False for left hold)
    and enabled broadcast to ctrl (nenv, nu). Disabled drives still record.
    Boolean second_order selects drives (nu,); all drive parameters have nu
    rows. First-order drives use ctrlrange and both taus, returning zero
    act_dot; second-order drives use omega and damping. Both project act to
    actrange and transmit the new force through (nenv, nu, nv) moments.
    """
    if ctrl.ndim != 2 or ctrl.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 (nenv, nu) ctrl')
    nenv, nu = ctrl.shape
    if any(state.shape != ctrl.shape or state.dtype != ctrl.dtype for state in (act, act_dot)):
        raise ValueError('act and act_dot must match ctrl')
    if actuator_moment.ndim != 3 or actuator_moment.shape[:2] != ctrl.shape or actuator_moment.dtype != ctrl.dtype:
        raise ValueError('expected (nenv, nu, nv) moments in ctrl precision')
    if ctrlrange.shape != (nu, 2) or actrange.shape != (nu, 2):
        raise ValueError('expected range pairs per drive')
    for param in (tau_rise, tau_release, omega, damping, gain, bias):
        if param.shape != (nu,):
            raise ValueError('expected one parameter per drive')
    time = np.broadcast_to(np.asarray(time, dtype=ctrl.dtype), (nenv,))
    delay = np.broadcast_to(np.asarray(delay, dtype=ctrl.dtype), ctrl.shape)
    if not np.isfinite(time).all() or not np.isfinite(delay).all() or np.any(delay < 0):
        raise ValueError('expected finite time and finite nonnegative delay')
    linear = np.broadcast_to(linear, ctrl.shape)
    enabled = np.broadcast_to(enabled, ctrl.shape)
    reset = np.broadcast_to(reset, (nenv,))
    second = np.broadcast_to(second_order, (nu,))
    if any(mask.dtype != np.bool_ for mask in (linear, enabled, reset, second)):
        raise ValueError('expected boolean masks')

    history, delayed, restart = _sample(history, time, ctrl, delay, linear, reset)
    first = ~second
    lag = drive_lag.run(act[:, first], delayed[:, first], timestep, tau_rise[first], tau_release[first],
                        ctrlrange[first], actrange[first], gain[first], bias[first],
                        enabled=enabled[:, first], reset=restart)
    spring = actuator_second_order.run(
        act[:, second], act_dot[:, second], delayed[:, second], timestep, omega[second], damping[second],
        actrange[second], gain[second], bias[second], actuator_moment[:, second],
        enabled=enabled[:, second], reset=restart)
    position, velocity, force = np.empty_like(act), np.zeros_like(act), np.empty_like(act)
    position[:, first], position[:, second] = lag.act, spring.act
    velocity[:, second] = spring.act_dot
    force[:, first], force[:, second] = lag.actuator_force, spring.actuator_force
    moment = np.where(enabled[:, first, None], actuator_moment[:, first], 0)
    total = spring.qfrc_actuator + np.einsum('euv,eu->ev', moment, lag.actuator_force)
    return DriveResult(history, delayed, position, velocity, force, total)
