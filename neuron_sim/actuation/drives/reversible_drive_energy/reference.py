"""Piecewise constant-torque rotor dynamics with a reversible gearbox."""

from typing import NamedTuple

import numpy as np


class ReversibleDriveResult(NamedTuple):
    load_torque: np.ndarray
    rotor_velocity: np.ndarray
    motor_work: np.ndarray
    load_work: np.ndarray
    kinetic_change: np.ndarray
    transmission_loss: np.ndarray
    recoverable_energy: np.ndarray


def run(rotor_velocity, motor_torque, external_torque, timestep, inertia, gear,
        drive_efficiency, backdrive_efficiency, recovery_limit=np.inf) -> ReversibleDriveResult:
    """Advance independent (nenv, nu) float32 or float64 axes over positive scalar seconds.

    The three state/effort arrays share shape and dtype. Other parameters broadcast
    per axis. Gear is rotor speed / output speed. External torque acts on the
    output; load_torque is its signed, time-averaged reaction on the rotor.
    At rest the gearbox holds if either departure direction would decelerate.

    Torques are constant at the ports. Split at zero speed and integrate each
    segment using mean speed. In joules, motor_work = load_work (delivered to
    the load) + kinetic_change + transmission_loss. Only negative motor work
    segments are recoverable, capped in joules per step before any netting.
    The cap does not change braking torque or gearbox loss.
    """
    speed, motor, external = map(np.asarray, (rotor_velocity, motor_torque, external_torque))
    dtype = speed.dtype
    if dtype not in (np.float32, np.float64) or motor.dtype != dtype or external.dtype != dtype:
        raise ValueError('expected matching float32 or float64 arrays')
    if speed.ndim != 2 or motor.shape != speed.shape or external.shape != speed.shape:
        raise ValueError('expected matching (nenv, nu) arrays')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a positive finite timestep')

    def parameter(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), speed.shape)

    inertia, gear, limit = map(parameter, (inertia, gear, recovery_limit))
    drive, back = map(parameter, (drive_efficiency, backdrive_efficiency))
    if not all(np.isfinite(value).all() for value in (speed, motor, external, inertia, gear)):
        raise ValueError('expected finite velocities, torques, inertias and gears')
    if not np.all((inertia > 0) & (gear != 0) & (limit >= 0)):
        raise ValueError('expected positive inertia, nonzero gear and nonnegative recovery limit')
    if not np.all((drive > 0) & (drive <= 1) & (back > 0) & (back <= 1)):
        raise ValueError('expected efficiencies in (0, 1]')

    ideal = external / gear
    driving, returning = ideal / drive, ideal * back
    lower = np.minimum(driving, returning)
    upper = np.maximum(driving, returning)
    static = np.clip(-motor, lower, upper)
    moving = np.where(speed > 0, lower, upper)
    acceleration = (motor + moving) / inertia
    trial = speed + acceleration * dt
    stops = ((speed > 0) & (trial < 0)) | ((speed < 0) & (trial > 0))
    first = np.divide(-speed, acceleration, out=np.full_like(speed, dt), where=stops)
    first = np.where(speed == 0, 0, np.minimum(first, dt))
    remaining = dt - first
    middle = np.where(stops | (speed == 0), 0, trial)
    end = middle + (motor + static) / inertia * remaining
    angle = (speed + middle) * 0.5 * first
    restart = end * 0.5 * remaining
    reaction = np.where(first == 0, static, moving + (static - moving) * (remaining / dt))
    work = motor * (angle + restart)
    delivered = -ideal * (angle + restart)
    kinetic = (motor + moving) * angle + (motor + static) * restart
    loss = (ideal - moving) * angle + (ideal - static) * restart
    braking = np.maximum(-motor * angle, 0) + np.maximum(-motor * restart, 0)
    return ReversibleDriveResult(reaction, end, work, delivered, kinetic, loss, np.minimum(braking, limit))
