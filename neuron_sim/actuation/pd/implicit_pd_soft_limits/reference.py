"""Batched implicit drives and unilateral joint stops."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


class SoftLimitResult(NamedTuple):
    actuator_force: np.ndarray
    limit_force: np.ndarray
    qvel: np.ndarray
    active: np.ndarray


def solve(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
          lower, upper, limit_kp, limit_kd, force_min=-np.inf, force_max=np.inf,
          enabled=True, limited=True, no_response=False, iterations=3) -> SoftLimitResult:
    """Return (nenv, nv) forces, end velocity and int8 side (-1 lower, +1 upper).

    inertia is (nenv, nv, nv) float32/64, SPD on responding axes. timestep
    is scalar or per environment. Other fields broadcast to (nenv, nv).
    enabled controls only the drive; limited controls only the stops.
    no_response prescribes unchanged velocity and suppresses both forces.

    Start with a drive-only prediction. Each round selects strict current or
    predicted violations with inward spring-damper force, then solves both
    feedback laws at the end state. A return releases when damping cancels
    the spring or the axis reenters. Clip drives once per round, refitting
    only the stops. Drop tensile reactions before updating actual velocity.
    The last submitted reactions define active; switches discovered by that
    velocity require another round. Fixed iterations do not imply convergence.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if dtype not in (np.float32, np.float64) or inertia.ndim != 3 or not np.array_equal(
        inertia, inertia.swapaxes(1, 2)
    ):
        raise ValueError('expected symmetric float32/64 inertia batch')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError('expected positive integer iterations')
    shape = inertia.shape[:2]
    enabled, limited, no_response = (np.broadcast_to(mask, shape) for mask in (enabled, limited, no_response))
    if any(mask.dtype != np.bool_ for mask in (enabled, limited, no_response)):
        raise ValueError('expected boolean masks')
    timestep = np.asarray(timestep, dtype=dtype)
    if timestep.ndim == 1:
        timestep = timestep[:, None]
    timestep = np.broadcast_to(timestep, (shape[0], 1))
    fields = (qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, lower, upper,
              limit_kp, limit_kd, force_min, force_max)
    (qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, lower, upper,
     limit_kp, limit_kd, force_min, force_max) = (np.broadcast_to(np.asarray(field, dtype=dtype), shape)
                                                for field in fields)
    if not np.all(timestep > 0) or any(not np.all(gain >= 0) for gain in (kp, kd, limit_kp, limit_kd)):
        raise ValueError('expected positive timestep and nonnegative gains')
    if not np.all((lower <= upper) & (force_min <= force_max)):
        raise ValueError('expected ordered bounds')

    drive = enabled & ~no_response
    stops = limited & ~no_response
    axes = np.arange(shape[1])
    mass = np.where(no_response[:, :, None] | no_response[:, None, :], 0, inertia)
    mass[:, axes, axes] += no_response
    factor, failed = _chol.factor(mass)
    if failed.any():
        raise ValueError('expected positive definite responding inertia')
    load = np.where(no_response, 0, qfrc_applied)
    pd_bias = np.where(drive, kp * (target_qpos - qpos) + kd * target_qvel, 0)
    pd_gain = np.where(drive, kd + timestep * kp, 0)
    stop_gain = limit_kd + timestep * limit_kp

    def implicit(bias, gain):
        matrix = mass.copy()
        matrix[:, axes, axes] += timestep * gain
        chol, failed = _chol.factor(matrix)
        if failed.any():
            raise ValueError('invalid effective inertia')
        return qvel + _chol.solve(chol, timestep * (load + bias - gain * qvel))

    def submit(velocity):
        return np.where(drive, np.clip(pd_bias - pd_gain * velocity, force_min, force_max), 0)

    actuator = submit(implicit(pd_bias, pd_gain))
    velocity = qvel + _chol.solve(factor, timestep * (load + actuator))
    for _ in range(iterations):
        predicted = qpos + timestep * velocity
        below = stops & ((qpos < lower) | (predicted < lower))
        above = stops & ((qpos > upper) | (predicted > upper))
        low_bias = limit_kp * np.where(below, lower - qpos, 0)
        high_bias = limit_kp * np.where(above, upper - qpos, 0)
        below &= low_bias > stop_gain * velocity
        above &= high_bias < stop_gain * velocity
        bias = np.where(below, low_bias, np.where(above, high_bias, 0))
        gain = np.where(below | above, stop_gain, 0)
        actuator = submit(implicit(pd_bias + bias, pd_gain + gain))
        reaction = bias - gain * implicit(actuator + bias, gain)
        reaction = np.where(below, np.maximum(reaction, 0), np.minimum(reaction, 0))
        velocity = qvel + _chol.solve(factor, timestep * (load + actuator + reaction))
    active = -np.sign(reaction).astype(np.int8)
    return SoftLimitResult(actuator, reaction, np.where(no_response, qvel, velocity), active)
