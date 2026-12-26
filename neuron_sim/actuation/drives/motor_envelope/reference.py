"""Batched shaft torque limits for a fixed transmission."""

from typing import NamedTuple

import numpy as np


class MotorResult(NamedTuple):
    actuator_velocity: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    shaft_power: np.ndarray
    saturated: np.ndarray


def run(actuator_moment, qvel, command, speed, drive, brake, valid=True) -> MotorResult:
    """Apply piecewise linear torque magnitudes at absolute shaft speed.

    actuator_moment (nenv, nu, nv), qvel (nenv, nv), command (nenv, nu)
    and the three (nu, nk) tables share float32 or float64 precision.
    Each finite speed row starts at zero and increases strictly to no-load
    speed (nk >= 2). Limits are finite and nonnegative. Drive ends at zero;
    both curves hold their last value beyond the final knot. Opposing
    commands brake; either direction at rest uses the drive curve.

    Boolean valid broadcasts to command.shape. Disabled rows ignore moment
    and command, return zero quantities and never saturate. Model tables are
    validated even for disabled motors. Equality at the limit is unsaturated.
    """
    dtype = qvel.dtype
    fields = actuator_moment, command, speed, drive, brake
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 arrays')
    nenv, nu, nv = actuator_moment.shape
    if qvel.shape != (nenv, nv) or command.shape != (nenv, nu):
        raise ValueError('inconsistent velocity or command shape')
    if (speed.ndim != 2 or speed.shape[0] != nu or speed.shape[1] < 2
            or drive.shape != speed.shape or brake.shape != speed.shape):
        raise ValueError('expected matching (nu, nk) tables with at least two knots')
    if (not np.isfinite(speed).all() or np.any(speed[:, 0] != 0) or np.any(speed[:, 1:] <= speed[:, :-1])):
        raise ValueError('speed knots must be finite and strictly increasing from zero')
    if (not np.isfinite(drive).all() or not np.isfinite(brake).all()
            or np.any(drive < 0) or np.any(brake < 0) or np.any(drive[:, -1] != 0)):
        raise ValueError('expected finite nonnegative limits and zero no-load drive torque')
    valid = np.broadcast_to(valid, command.shape)
    if valid.dtype != np.bool_:
        raise ValueError('expected boolean valid')

    moment = np.where(valid[..., None], actuator_moment, 0)
    request = np.where(valid, command, 0)
    velocity = (moment @ qvel[..., None])[..., 0]
    braking = ((velocity > 0) & (request < 0)) | ((velocity < 0) & (request > 0))
    magnitude = np.minimum(np.abs(velocity), speed[:, -1])
    upper = np.count_nonzero(magnitude[..., None] > speed[:, 1:-1], axis=-1) + 1
    motor = np.arange(nu)
    lower = upper - 1
    start = speed[motor, lower]
    fraction = (magnitude - start) / (speed[motor, upper] - start)
    left = np.where(braking, brake[motor, lower], drive[motor, lower])
    right = np.where(braking, brake[motor, upper], drive[motor, upper])
    limit = (1 - fraction) * left + fraction * right
    force = np.clip(request, -limit, limit)
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return MotorResult(velocity, force, load, velocity * force, np.abs(request) > limit)
