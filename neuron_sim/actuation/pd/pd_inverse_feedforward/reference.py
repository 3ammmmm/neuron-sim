"""Implicit joint PD with current-frame inverse dynamics feedforward."""

import numpy as np

from neuron_sim.actuation.pd.implicit_pd_coupled.reference import _solve


def step(inertia, qfrc_bias, qpos, qvel, target_qpos, target_qvel, target_qacc, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True, passive=False, feedforward=True, qfrc_applied=0):
    """Return feedforward force, unlimited force, qfrc_actuator, qacc and position, velocity, acceleration errors.

    Inertia is a float32/64 SPD batch (nenv, nv, nv). Timestep is scalar or
    per environment. Other inputs broadcast to (nenv, nv), the output shape.
    Each driven coordinate has a unit direct drive. Passive and disabled
    coordinates receive no drive but remain in the full target mass product
    and both solves. Zero gains alone do not disable feedforward.

    Turning feedforward off removes both M @ target_qacc and bias compensation,
    not the physical bias in M @ qacc + qfrc_bias = qfrc_actuator + qfrc_applied.
    Clip the combined command once without refitting other drives. Errors are
    fixed targets minus actual semi-implicit end state and actual acceleration.
    """
    inertia = np.asarray(inertia)
    if inertia.dtype not in (np.float32, np.float64):
        raise ValueError("Expected float32 or float64 inertia")
    if inertia.ndim != 3 or not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError("Expected a symmetric inertia batch")
    shape = inertia.shape[:2]
    timestep = np.asarray(timestep, dtype=inertia.dtype)
    if timestep.ndim == 1:
        timestep = timestep[:, None]
    timestep = np.broadcast_to(timestep, (shape[0], 1))
    qfrc_bias, qpos, qvel, target_qpos, target_qvel, target_qacc, kp, kd, force_min, force_max, qfrc_applied = (
        np.broadcast_to(np.asarray(value, dtype=inertia.dtype), shape)
        for value in (qfrc_bias, qpos, qvel, target_qpos, target_qvel, target_qacc, kp, kd,
                      force_min, force_max, qfrc_applied)
    )
    if np.any(timestep <= 0) or np.any(kp < 0) or np.any(kd < 0) or np.any(force_min > force_max):
        raise ValueError("Expected positive timesteps, nonnegative gains and ordered force limits")

    active = np.broadcast_to(np.logical_and(enabled, np.logical_not(passive)), shape)
    use_ff = active & np.broadcast_to(feedforward, shape).astype(bool, copy=False)
    feedforward_force = np.where(use_ff, (inertia @ target_qacc[..., None])[..., 0] + qfrc_bias, 0)
    kp = np.where(active, kp, 0)
    kd = np.where(active, kd, 0)
    free_force = feedforward_force + kp * (target_qpos - qpos - timestep * qvel) + kd * (target_qvel - qvel)
    diagonal = timestep * (kd + timestep * kp)
    effective = inertia.copy()
    axes = np.arange(shape[1])
    effective[:, axes, axes] += diagonal
    load = qfrc_applied - qfrc_bias
    implicit_qacc = _solve(effective, free_force + load)
    unlimited_force = free_force - diagonal * implicit_qacc
    qfrc_actuator = np.where(active, np.clip(unlimited_force, force_min, force_max), 0)
    qacc = _solve(inertia, qfrc_actuator + load)
    end_qvel = qvel + timestep * qacc
    end_qpos = qpos + timestep * end_qvel
    return (feedforward_force, unlimited_force, qfrc_actuator, qacc,
            target_qpos - end_qpos, target_qvel - end_qvel, target_qacc - qacc)
