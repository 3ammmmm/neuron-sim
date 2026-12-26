"""Per-axis gain transitions for coupled implicit PD."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.implicit_pd_coupled.reference import _solve


class History(NamedTuple):
    kp: np.ndarray
    kd: np.ndarray
    enabled: np.ndarray
    actuator_force: np.ndarray
    bias: np.ndarray
    remaining: np.ndarray


class StepResult(NamedTuple):
    bias: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    qvel: np.ndarray
    qpos: np.ndarray
    history: History


def step(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         duration, history=None, *, enabled=True, force_min=-np.inf, force_max=np.inf):
    """Return actual end state and history for the next step.

    Inertia is an SPD float32/64 (nenv, nv, nv) batch. Timestep is scalar or
    per environment. Other inputs broadcast to (nenv, nv). Pass history=None
    for direct cold start, otherwise pass the previous result's history.

    On either gain changing or re-enable, match feedback at the current state
    to the last delivered force (zero when disabled). Sample duration in seconds
    at that instant: zero bypasses matching, otherwise hold the full offset for
    this solve and decay linearly at frame boundaries. End-state feedback can
    still change force within the step. Disabling cancels the transition.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if (dtype not in (np.float32, np.float64) or inertia.ndim != 3
            or not np.array_equal(inertia, inertia.swapaxes(1, 2))):
        raise ValueError('expected symmetric float32/64 inertia batch')
    shape = inertia.shape[:2]
    dt = np.asarray(timestep, dtype=dtype)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (shape[0], 1))
    enabled = np.broadcast_to(enabled, shape)
    if enabled.dtype != bool or not np.all(np.isfinite(dt) & (dt > 0)):
        raise ValueError('expected boolean enabled and positive finite timestep')
    qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, duration, force_min, force_max = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape) for value in
        (qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, duration, force_min, force_max)
    )
    if not all(np.all(np.isfinite(value) & (value >= 0)) for value in (kp, kd, duration)):
        raise ValueError('expected finite nonnegative gains and duration')
    if not np.all(force_min <= force_max):
        raise ValueError('expected ordered force limits')

    kp = np.where(enabled, kp, 0)
    kd = np.where(enabled, kd, 0)
    feedback = kp * (target_qpos - qpos) + kd * (target_qvel - qvel)
    if history is None:
        bias = np.zeros_like(feedback)
        remaining = np.zeros_like(feedback)
    else:
        if any(field.shape != shape or field.dtype != dtype for field in
               (history.kp, history.kd, history.actuator_force, history.bias, history.remaining)) or (
                history.enabled.shape != shape or history.enabled.dtype != bool):
            raise ValueError('history must match the current batch and precision')
        switch = ~history.enabled | (kp != history.kp) | (kd != history.kd)
        remaining = np.where(enabled, np.where(switch, duration, history.remaining), 0)
        offset = np.where(switch, history.actuator_force - feedback, history.bias)
        bias = np.where(remaining > 0, offset, 0)

    free = feedback + bias - dt * kp * qvel
    diagonal = dt * (kd + dt * kp)
    effective = inertia.copy()
    axes = np.arange(shape[1])
    effective[:, axes, axes] += diagonal
    predicted = _solve(effective, free + qfrc_applied)
    unlimited = free - diagonal * predicted
    force = np.where(enabled, np.clip(unlimited, force_min, force_max), 0)
    qacc = _solve(inertia, force + qfrc_applied)
    velocity = qvel + dt * qacc
    left = np.maximum(remaining - dt, 0)
    fraction = np.divide(left, remaining, out=np.zeros_like(left), where=remaining > 0)
    following = History(kp, kd, enabled.copy(), force.copy(), bias * fraction, left)
    return StepResult(bias, unlimited, force, qacc, velocity, qpos + dt * velocity, following)
