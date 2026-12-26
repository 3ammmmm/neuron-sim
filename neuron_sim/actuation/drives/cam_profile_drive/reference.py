"""Periodic cubic Hermite cam and inverse transmission of follower loads."""

from typing import NamedTuple

import numpy as np


class CamResult(NamedTuple):
    interval: np.ndarray
    actuator_length: np.ndarray
    actuator_moment: np.ndarray
    curvature: np.ndarray
    actuator_velocity: np.ndarray
    actuator_acceleration: np.ndarray
    drive_torque: np.ndarray


def run(qpos, qvel, qacc, load_force, angle, lift, slope, drive_efficiency=1, regen_efficiency=1) -> CamResult:
    """Evaluate a shared profile for matching float32/64 arrays (nenv, ...).

    The 1-D knots span [0, period] with identical endpoint lifts and
    angular slopes. At knots use the right interval, including for the
    second angular derivative (curvature). The first derivative is the
    signed actuator moment. Load is the force required at the follower:
    positive output power costs extra input torque, negative power returns
    only a fraction, and zero power uses ideal virtual work.
    """
    qpos, qvel, qacc, load_force = map(np.asarray, (qpos, qvel, qacc, load_force))
    dtype = qpos.dtype
    if not qpos.ndim or dtype not in (np.float32, np.float64):
        raise ValueError('expected batched float32 or float64 positions')
    for value in (qpos, qvel, qacc, load_force):
        if value.shape != qpos.shape or value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError('expected finite state and load with matching shape and precision')

    angle, lift, slope = map(np.asarray, (angle, lift, slope))
    if angle.ndim != 1 or angle.size < 2 or lift.shape != angle.shape or slope.shape != angle.shape:
        raise ValueError('expected three equal knot vectors with at least two entries')
    if any(table.dtype.kind not in 'fiu' for table in (angle, lift, slope)):
        raise ValueError('expected real cam profile')
    if angle[0] != 0 or lift[0] != lift[-1] or slope[0] != slope[-1]:
        raise ValueError('profile must start at zero angle and close in lift and slope')
    angle, lift, slope = (table.astype(dtype, copy=False) for table in (angle, lift, slope))
    if not all(np.isfinite(table).all() for table in (angle, lift, slope)) or np.any(np.diff(angle) <= 0):
        raise ValueError('expected finite knots with strictly increasing angles')

    def efficiency(value):
        value = np.asarray(value)
        if value.dtype.kind not in 'fiu' or not np.all((value > 0) & (value <= 1)):
            raise ValueError('expected efficiency in (0, 1]')
        value = value.astype(dtype, copy=False)
        if np.any(value == 0):
            raise ValueError('efficiency underflows at working precision')
        return np.broadcast_to(value, qpos.shape)

    drive = efficiency(drive_efficiency)
    regen = efficiency(regen_efficiency)
    phase = np.remainder(qpos, angle[-1])
    interval = np.searchsorted(angle[1:-1], phase, side='right').astype(np.int32)
    right = interval + 1
    width = angle[right] - angle[interval]
    fraction = (phase - angle[interval]) / width
    complement = 1 - fraction
    start, end = lift[interval], lift[right]
    left_slope, right_slope = slope[interval], slope[right]
    delta = end - start
    blend = fraction * complement
    length = start + delta * fraction**2 * (3 - 2 * fraction) + width * blend * (
        complement * left_slope - fraction * right_slope)
    correction = 6 * (delta / width) - 3 * (left_slope + right_slope)
    moment = complement * left_slope + fraction * right_slope + blend * correction
    curvature = (right_slope - left_slope + (1 - 2 * fraction) * correction) / width
    velocity = moment * qvel
    acceleration = curvature * qvel**2 + moment * qacc
    torque = load_force * moment
    moving = (torque != 0) & (qvel != 0)
    returning = np.signbit(torque) != np.signbit(qvel)
    np.divide(torque, drive, out=torque, where=moving & ~returning)
    np.multiply(torque, regen, out=torque, where=moving & returning)
    return CamResult(interval, length, moment, curvature, velocity, acceleration, torque)
