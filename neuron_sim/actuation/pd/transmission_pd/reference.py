"""Implicit PD with a frozen, possibly rectangular transmission."""

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


def _solve(matrix, impulse):
    lower, failed = _chol.factor(matrix)
    if np.any(failed):
        raise ValueError("Expected positive definite inertia")
    return _chol.solve(lower, impulse)


def step(inertia, actuator_moment, actuator_length, actuator_velocity, target_length, target_velocity,
         kp, kd, timestep, force_min=-np.inf, force_max=np.inf, enabled=True, qfrc_applied=0):
    """Return unlimited_force, actuator_force, qfrc_actuator and actual delta_qvel.

    Inertia is SPD (nenv, nv, nv) float32/64. Moment J is (nenv, nu, nv).
    Actuator inputs broadcast to (nenv, nu), external loads to (nenv, nv),
    and timestep is scalar or per environment. The first two outputs are
    actuator vectors, the last two generalized vectors (excluding external
    loads from qfrc_actuator only).

    With fixed targets, end velocity is actuator_velocity + J @ delta_qvel
    and end length advances at that velocity. Solve jointly, clip once per
    actuator without refitting the others, then recompute the velocity change.
    Disabled actuators produce zero even when their limits exclude zero.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if dtype not in (np.float32, np.float64):
        raise ValueError("Expected float32 or float64 inertia")
    if inertia.ndim != 3 or not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError("Expected a symmetric inertia batch")
    moment = np.asarray(actuator_moment, dtype=dtype)
    if moment.ndim != 3 or moment.shape[::2] != inertia.shape[:2]:
        raise ValueError("Expected actuator_moment of shape (nenv, nu, nv)")
    shape = moment.shape[:2]
    timestep = np.asarray(timestep, dtype=dtype)
    if timestep.ndim == 1:
        timestep = timestep[:, None]
    timestep = np.broadcast_to(timestep, (shape[0], 1))
    qfrc_applied = np.broadcast_to(np.asarray(qfrc_applied, dtype=dtype), inertia.shape[:2])
    length, velocity, target_length, target_velocity, kp, kd, force_min, force_max = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        for value in (actuator_length, actuator_velocity, target_length, target_velocity, kp, kd, force_min, force_max)
    )
    if np.any(timestep <= 0) or np.any(kp < 0) or np.any(kd < 0):
        raise ValueError("Expected positive timestep and nonnegative gains")
    if np.any(force_min > force_max):
        raise ValueError("Expected ordered force limits")

    enabled = np.broadcast_to(enabled, shape)
    kp = np.where(enabled, kp, 0)
    kd = np.where(enabled, kd, 0)
    free_force = kp * (target_length - length - timestep * velocity) + kd * (target_velocity - velocity)
    damping = kd + timestep * kp
    transpose = moment.swapaxes(1, 2)
    effective = inertia + transpose @ ((timestep * damping)[..., None] * moment)
    free_load = (transpose @ free_force[..., None])[..., 0] + qfrc_applied
    implicit_delta = _solve(effective, timestep * free_load)
    unlimited_force = free_force - damping * (moment @ implicit_delta[..., None])[..., 0]
    actuator_force = np.where(enabled, np.clip(unlimited_force, force_min, force_max), 0)
    qfrc_actuator = (transpose @ actuator_force[..., None])[..., 0]
    delta_qvel = _solve(inertia, timestep * (qfrc_actuator + qfrc_applied))
    return unlimited_force, actuator_force, qfrc_actuator, delta_qvel
