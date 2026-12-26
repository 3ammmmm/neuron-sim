"""Coupled implicit PD for small contact-free systems."""

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


def _solve(matrix, rhs):
    lower, failed = _chol.factor(matrix)
    if np.any(failed):
        raise ValueError("Expected positive definite inertia")
    return _chol.solve(lower, rhs)


def step(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True):
    """Return (unlimited_force, actuator_force, qacc), each shaped (nenv, nv).

    inertia is a symmetric positive definite (nenv, nv, nv) float32/64 batch.
    timestep is scalar or per environment; other inputs broadcast to (nenv, nv).
    Targets stay fixed; both errors use the implicit end state, with position
    advanced by the end velocity. Disabled drives contribute zero even if
    their limits exclude zero, but their degrees of freedom remain dynamic.

    Clip once without refitting feedback. Solve the original inertia equation
    with the submitted force plus external load, not a constrained PD optimum.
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
    qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, force_min, force_max = (
        np.broadcast_to(np.asarray(value, dtype=inertia.dtype), shape)
        for value in (qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, force_min, force_max)
    )
    if np.any(timestep <= 0) or np.any(kp < 0) or np.any(kd < 0):
        raise ValueError("Expected positive timestep and nonnegative gains")
    if np.any(force_min > force_max):
        raise ValueError("Expected ordered force limits")

    enabled = np.broadcast_to(enabled, shape)
    kp = np.where(enabled, kp, 0)
    kd = np.where(enabled, kd, 0)
    free_feedback = kp * (target_qpos - qpos - timestep * qvel) + kd * (target_qvel - qvel)
    feedback_diag = timestep * (kd + timestep * kp)
    effective = inertia.copy()
    axes = np.arange(shape[1])
    effective[:, axes, axes] += feedback_diag
    implicit_qacc = _solve(effective, free_feedback + qfrc_applied)
    unlimited_force = free_feedback - feedback_diag * implicit_qacc
    actuator_force = np.where(enabled, np.clip(unlimited_force, force_min, force_max), 0)
    qacc = _solve(inertia, actuator_force + qfrc_applied)
    return unlimited_force, actuator_force, qacc
