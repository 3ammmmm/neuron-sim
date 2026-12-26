"""Piecewise cubic trajectory tracking with coupled implicit PD."""

import numpy as np

from neuron_sim.actuation.pd.implicit_pd_coupled.reference import _solve


def _sample(time, key_time, key_qpos, key_qvel):
    index = np.searchsorted(key_time, time, side="right") - 1
    segment = np.clip(index, 0, key_time.size - 2)
    start = key_time[segment]
    duration = (key_time[segment + 1] - start)[:, None]
    elapsed = (np.clip(time, key_time[0], key_time[-1]) - start)[:, None]
    pos = key_qpos[segment]
    vel = key_qvel[segment]
    slope = (key_qpos[segment + 1] - pos) / duration
    quadratic = (3 * slope - 2 * vel - key_qvel[segment + 1]) / duration
    cubic = (vel + key_qvel[segment + 1] - 2 * slope) / (duration * duration)
    target_qpos = pos + elapsed * (vel + elapsed * (quadratic + elapsed * cubic))
    target_qvel = vel + elapsed * (2 * quadratic + 3 * elapsed * cubic)
    target_qacc = 2 * quadratic + 6 * elapsed * cubic
    hold = ((index < 0) | (index == key_time.size - 1))[:, None]
    endpoint = np.where((index < 0)[:, None], key_qpos[0], key_qpos[-1])
    return np.where(hold, endpoint, target_qpos), np.where(hold, 0, target_qvel), np.where(hold, 0, target_qacc)


def step(inertia, qpos, qvel, time, key_time, key_qpos, key_qvel, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True, qfrc_applied=0):
    """Return target_qpos, target_qvel, target_qacc, unlimited_force, actuator_force, qacc.

    Inertia is SPD (nenv, nv, nv) float32/64. Shared key_time (nkey,) and
    key_qpos/key_qvel (nkey, nv) define Hermite segments [start, end).
    Before the first key and from the last key onward, hold position at rest.
    Time and timestep are scalar or per environment. Other inputs broadcast
    to (nenv, nv), the shape of each output.

    Sample at time, then freeze targets for end-state feedback. Mask the
    full inertia feedforward and feedback by drive, clip their sum once,
    and recompute acceleration with the original inertia and external load.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if dtype not in (np.float32, np.float64):
        raise ValueError("Expected float32 or float64 inertia")
    if inertia.ndim != 3 or not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError("Expected a symmetric inertia batch")
    shape = inertia.shape[:2]
    key_time, key_qpos, key_qvel, time, timestep = (
        np.asarray(value, dtype=dtype) for value in (key_time, key_qpos, key_qvel, time, timestep)
    )
    if (key_time.ndim != 1 or key_time.size < 2 or not np.isfinite(key_time).all()
            or np.any(np.diff(key_time) <= 0)):
        raise ValueError("Expected at least two strictly increasing finite key times")
    if key_qpos.shape != (key_time.size, shape[1]) or key_qvel.shape != key_qpos.shape:
        raise ValueError("Expected key positions and velocities of shape (nkey, nv)")
    time = np.broadcast_to(time[:, None] if time.ndim == 1 else time, (shape[0], 1))[:, 0]
    timestep = np.broadcast_to(timestep[:, None] if timestep.ndim == 1 else timestep, (shape[0], 1))
    qpos, qvel, kp, kd, force_min, force_max, qfrc_applied = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        for value in (qpos, qvel, kp, kd, force_min, force_max, qfrc_applied)
    )
    if np.any(timestep <= 0) or np.any(kp < 0) or np.any(kd < 0) or np.any(force_min > force_max):
        raise ValueError("Expected positive timesteps, nonnegative gains and ordered force limits")

    targets = _sample(time, key_time, key_qpos, key_qvel)
    target_qpos, target_qvel, target_qacc = targets
    feedforward = (inertia @ target_qacc[..., None])[..., 0]
    feedback = kp * (target_qpos - qpos - timestep * qvel) + kd * (target_qvel - qvel)
    free_force = np.where(enabled, feedforward + feedback, 0)
    diagonal = np.where(enabled, timestep * (kd + timestep * kp), 0)
    effective = inertia.copy()
    axes = np.arange(shape[1])
    effective[:, axes, axes] += diagonal
    implicit_qacc = _solve(effective, free_force + qfrc_applied)
    unlimited_force = free_force - diagonal * implicit_qacc
    actuator_force = np.where(enabled, np.clip(unlimited_force, force_min, force_max), 0)
    qacc = _solve(inertia, actuator_force + qfrc_applied)
    return *targets, unlimited_force, actuator_force, qacc
