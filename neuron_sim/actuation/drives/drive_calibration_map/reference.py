"""Signed drive torque and loss from rectangular calibration maps."""

from typing import NamedTuple

import numpy as np


class CalibrationResult(NamedTuple):
    actuator_velocity: np.ndarray
    actuator_force: np.ndarray
    loss_power: np.ndarray
    qfrc_actuator: np.ndarray


def _interval(axis, map_id, value):
    value = np.clip(value, axis[map_id, 0], axis[map_id, -1])
    lower = np.count_nonzero(value[..., None] >= axis[map_id, 1:-1], axis=-1)
    upper = lower + 1
    start = axis[map_id, lower]
    end = axis[map_id, upper]
    fraction = (value - start) / (end - start)
    return np.where(value == end, upper, lower), np.where(value == start, lower, upper), fraction


def run(actuator_moment, qvel, command, map_id, speed_axis, command_axis, torque, loss, valid=True):
    """Look up (signed moment @ qvel, command), clipping only the lookup coordinates.

    Moment (nenv, nu, nv), qvel (nenv, nv), command (nenv, nu), strictly
    increasing axes (nmap, ns)/(nmap, nc) and torque/loss (nmap, ns, nc)
    share float32 or float64 precision. Loss is nonnegative power. NaN marks
    a missing sample: a query needing it raises ValueError, but an exact
    grid line or corner needs only samples on that line or corner.

    Integer zero-based map_id and boolean valid broadcast to command.shape.
    Disabled channels ignore their ID, moment and command and return zeros.
    Malformed tables, infinities and negative losses are always errors.
    """
    dtype = qvel.dtype
    fields = actuator_moment, command, speed_axis, command_axis, torque, loss
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 arrays')
    nenv, nu, nv = actuator_moment.shape
    if qvel.shape != (nenv, nv) or command.shape != (nenv, nu):
        raise ValueError('inconsistent velocity or command shape')
    nmap, ns, nc = torque.shape
    if (not nmap or min(ns, nc) < 2 or loss.shape != torque.shape
            or speed_axis.shape != (nmap, ns) or command_axis.shape != (nmap, nc)):
        raise ValueError('expected maps indexed by speed then command, with at least two knots per axis')
    for axis in (speed_axis, command_axis):
        if not np.isfinite(axis).all() or np.any(axis[:, 1:] <= axis[:, :-1]):
            raise ValueError('axes must be finite and strictly increasing')
    if np.isinf(torque).any() or np.isinf(loss).any() or np.any(loss < 0):
        raise ValueError('infinite sample or negative loss')

    valid = np.broadcast_to(valid, command.shape)
    map_id = np.broadcast_to(map_id, command.shape)
    if valid.dtype != np.bool_ or map_id.dtype.kind not in 'iu':
        raise ValueError('expected boolean valid and integer map_id')
    if np.any(valid & ((map_id < 0) | (map_id >= nmap))):
        raise ValueError('map_id out of range')
    map_id = np.where(valid, map_id, 0)
    moment = np.where(valid[..., None], actuator_moment, 0)
    velocity = (moment @ qvel[..., None])[..., 0]
    request = np.where(valid, command, 0)
    if not np.isfinite(velocity).all() or not np.isfinite(request).all():
        raise ValueError('nonfinite lookup coordinate')
    slow, fast, speed_weight = _interval(speed_axis, map_id, velocity)
    low, high, command_weight = _interval(command_axis, map_id, request)

    def interpolate(table):
        def row(index):
            return ((1 - command_weight) * table[map_id, index, low]
                    + command_weight * table[map_id, index, high])

        result = np.where(valid, (1 - speed_weight) * row(slow) + speed_weight * row(fast), 0)
        if np.isnan(result).any():
            raise ValueError('missing calibration sample')
        return result

    force = interpolate(torque)
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return CalibrationResult(velocity, force, interpolate(loss), load)
