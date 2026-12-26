"""Fixed-round motor and stop impulses on shared scalar axes."""

from typing import NamedTuple

import numpy as np


class MotorLimitResult(NamedTuple):
    impulse: np.ndarray
    active: np.ndarray
    qvel: np.ndarray
    work: np.ndarray


def pgs_motor_limit(qpos, qvel, inv_inertia, motor_axis, target, torque_limit,
                    limits, enabled, dt, iterations):
    """Solve one frame from free velocity and zero accumulated impulses.

    qpos, qvel and diagonal inv_inertia are (env, axis); limits append a
    (lower, upper) dimension. motor_axis maps each motor to a common axis
    index; target speed and nonnegative torque_limit are (env, motor).
    Use a common floating dtype and positive scalar or (env,) dt.

    Boolean enabled, signed impulse and active (nonzero final impulse) are
    (env, row): motors first, then lower (+), upper (-) for each axis.
    Stops constrain qpos + dt * qvel. Work per motor sums actual impulse
    changes times the midpoint speed of each individual submission.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    nenv, naxis = qvel.shape
    nmotor = target.shape[1]
    dt = np.broadcast_to(np.asarray(dt, dtype=qvel.dtype), (nenv,))[:, None]
    if np.any(dt <= 0):
        raise ValueError('dt must be positive')
    motor_axis = np.asarray(motor_axis)
    if (motor_axis.shape != (nmotor,) or (nmotor and motor_axis.dtype.kind not in 'iu')
            or np.any(motor_axis < 0) or np.any(motor_axis >= naxis)):
        raise ValueError('expected one valid axis index per motor')
    axes = np.concatenate((motor_axis.astype(np.intp), np.repeat(np.arange(naxis), 2)))
    response = inv_inertia[:, axes]
    live = enabled & (response > 0)
    budget = np.where(live[:, :nmotor], torque_limit, 0) * dt
    if np.any(budget < 0):
        raise ValueError('torque_limit must be nonnegative')
    lower = np.zeros_like(response)
    upper = np.zeros_like(response)
    lower[:, :nmotor], upper[:, :nmotor] = -budget, budget
    upper[:, nmotor::2] = np.inf
    lower[:, nmotor + 1::2] = -np.inf
    stop_speed = (limits - qpos[..., None]).reshape(nenv, 2 * naxis) / dt
    goal = np.where(live, np.concatenate((target, stop_speed), axis=1), 0)
    diagonal = np.where(live, response, 1)
    impulse = np.zeros_like(response)
    velocity = qvel.copy()
    work = np.zeros_like(target)

    for _ in range(iterations):
        for row, axis in enumerate(axes):
            speed = velocity[:, axis]
            old = impulse[:, row]
            trial = old + (goal[:, row] - speed) / diagonal[:, row]
            new = np.where(live[:, row], np.clip(trial, lower[:, row], upper[:, row]), 0)
            delta = new - old
            updated = speed + diagonal[:, row] * delta
            if row < nmotor:
                work[:, row] += delta * (speed + updated) * 0.5
            velocity[:, axis] = updated
            impulse[:, row] = new

    return MotorLimitResult(impulse, impulse != 0, velocity, work)
