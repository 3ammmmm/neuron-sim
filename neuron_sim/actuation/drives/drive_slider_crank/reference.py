"""Independent planar slider-crank drives on offset horizontal guides."""

from typing import NamedTuple

import numpy as np


class SliderCrankResult(NamedTuple):
    actuator_length: np.ndarray
    actuator_moment: np.ndarray
    actuator_velocity: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    power: np.ndarray
    work: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    reachable: np.ndarray
    valid: np.ndarray


def run(qpos, qvel, ctrl, crank, rod, offset, branch, stroke, forcerange, dt) -> SliderCrankResult:
    """Sample one crank per slot at fixed angle and speed over dt seconds.

    qpos (rad), qvel (rad/s) and requested slider force ctrl are matching
    (nenv, nu) float arrays. Geometry broadcasts to that shape; branch is
    the sign (+1 or -1) of slider x minus crank-pin x. The guide is y=offset.
    Stroke and force bounds broadcast to (nenv, nu, 2). At or past a stop,
    suppress outward force only, without projecting the measured kinematics.
    Work is signed instantaneous power times dt, not an integrated trajectory.

    Unreachable slots return zero measurements and response. At tangency
    the position and stops are defined but the Jacobian is not: reachable
    is true, valid is false and moment, velocity and effort are zero.
    A regular dead center (zero moment) remains valid.
    """
    qpos, qvel, ctrl = map(np.asarray, (qpos, qvel, ctrl))
    dtype = qpos.dtype
    shape = qpos.shape
    if qpos.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected (nenv, nu) float32 or float64 angles')
    for value in (qpos, qvel, ctrl):
        if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError('expected matching finite state and control arrays')

    def parameter(value, size=shape):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), size)
        if not np.isfinite(array).all():
            raise ValueError('expected finite parameters')
        return array

    crank, rod, offset, branch = map(parameter, (crank, rod, offset, branch))
    low, high = np.moveaxis(parameter(stroke, shape + (2,)), -1, 0)
    minimum, maximum = np.moveaxis(parameter(forcerange, shape + (2,)), -1, 0)
    dt = parameter(dt, ())
    if np.any((crank <= 0) | (rod <= 0) | (np.abs(branch) != 1)):
        raise ValueError('expected positive lengths and branch +/-1')
    if dt < 0 or np.any((low > high) | (minimum > 0) | (maximum < 0)):
        raise ValueError('expected nonnegative dt, ordered stroke and force range containing zero')

    pin_x = crank * np.cos(qpos)
    pin_y = crank * np.sin(qpos)
    gap = offset - pin_y
    clearance = rod - np.abs(gap)
    reachable = clearance >= 0
    valid = clearance > 0
    span = branch * np.sqrt(np.maximum(clearance, 0) * (rod + np.abs(gap)))
    length = np.where(reachable, pin_x + span, 0)
    moment = np.where(valid, gap * pin_x / np.where(valid, span, 1) - pin_y, 0)
    velocity = moment * qvel
    lower = reachable & (length <= low)
    upper = reachable & (length >= high)
    force = np.clip(ctrl, minimum, maximum)
    blocked = (lower & (force < 0)) | (upper & (force > 0))
    force = np.where(valid & ~blocked, force, 0)
    power = force * velocity
    return SliderCrankResult(length, moment, velocity, force, moment * force, power, power * dt,
                             lower, upper, reachable, valid)
