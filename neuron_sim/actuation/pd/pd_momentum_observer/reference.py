"""Momentum disturbance observer for coupled direct-drive implicit PD."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.implicit_pd_coupled.reference import _solve


class History(NamedTuple):
    prediction: np.ndarray
    timestep: np.ndarray
    estimate: np.ndarray
    valid: np.ndarray


class Result(NamedTuple):
    momentum: np.ndarray
    residual: np.ndarray
    compensation: np.ndarray
    unlimited_force: np.ndarray
    qfrc_actuator: np.ndarray
    qacc: np.ndarray
    history: History


def step(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, timestep, time_constant,
         history=None, *, qfrc_applied=0, qfrc_bias=0, compensation_limit=np.inf,
         force_min=-np.inf, force_max=np.inf, enabled=True, observing=True, reset=False):
    """Consume a momentum measurement and issue the next bounded command.

    Inertia is a float32/64 SPD batch (nenv, nv, nv), frozen over each
    interval. Timestep and reset are scalar or per environment; other inputs
    broadcast to (nenv, nv). Known net force is applied minus bias. Any
    unmodelled change in M @ qvel is attributed to external disturbance.

    Pass back Result.history unchanged. Its prediction includes the actual
    clipped drive and known load, not the disturbance. Filter the momentum
    residual divided by the elapsed (previous) step with backward Euler,
    using the current time constant (zero means instantaneous). Only the
    negative feedback contribution is bounded, not the stored estimate.
    qacc is the nominal response without unknown external disturbance.

    Disabling a drive also releases its history; observing=False releases
    history but keeps ordinary PD. On first use, reset or reacquisition,
    start from measured momentum with zero residual and estimate.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if (dtype not in (np.float32, np.float64) or inertia.ndim != 3
            or not np.array_equal(inertia, inertia.swapaxes(1, 2))):
        raise ValueError("Expected a symmetric float32 or float64 inertia batch")
    shape = inertia.shape[:2]

    def per_env(value, kind):
        value = np.asarray(value, dtype=kind)
        return np.broadcast_to(value[:, None] if value.ndim == 1 else value, (shape[0], 1))

    timestep = per_env(timestep, dtype)
    enabled = np.broadcast_to(np.asarray(enabled, dtype=bool), shape)
    valid = enabled & np.broadcast_to(observing, shape).astype(bool, copy=False)
    (qpos, qvel, target_qpos, target_qvel, kp, kd, time_constant, qfrc_applied, qfrc_bias,
     compensation_limit, force_min, force_max) = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        for value in (qpos, qvel, target_qpos, target_qvel, kp, kd, time_constant, qfrc_applied,
                      qfrc_bias, compensation_limit, force_min, force_max)
    )
    if not np.all(np.isfinite(timestep) & (timestep > 0)) or np.any(kp < 0) or np.any(kd < 0):
        raise ValueError("Expected positive timestep and nonnegative gains")
    if not np.all(np.isfinite(time_constant) & (time_constant >= 0)) or not np.all(compensation_limit >= 0):
        raise ValueError("Expected nonnegative time constant and compensation limit")
    if not np.all(force_min <= force_max):
        raise ValueError("Expected ordered force limits")

    momentum = (inertia @ qvel[..., None])[..., 0]
    if history is None:
        residual = np.zeros_like(momentum)
        estimate = np.zeros_like(momentum)
    else:
        for field, size, kind in zip(history, (shape, timestep.shape, shape, shape),
                                     (dtype, dtype, dtype, bool), strict=True):
            if field.shape != size or field.dtype != kind:
                raise ValueError("History must match the drive batch and precision")
        keep = valid & history.valid & ~per_env(reset, bool)
        residual = np.where(keep, momentum - history.prediction, 0)
        elapsed = np.where(keep, history.timestep, timestep)
        estimate = (time_constant * np.where(keep, history.estimate, 0) + residual) / (time_constant + elapsed)
    compensation = np.clip(-estimate, -compensation_limit, compensation_limit)
    load = qfrc_applied - qfrc_bias
    free = np.where(enabled, kp * (target_qpos - qpos - timestep * qvel) + kd * (target_qvel - qvel), 0)
    diagonal = np.where(enabled, timestep * (kd + timestep * kp), 0)
    effective = inertia.copy()
    axes = np.arange(shape[1])
    effective[:, axes, axes] += diagonal
    request = free + compensation
    unlimited_force = request - diagonal * _solve(effective, request + load)
    qfrc_actuator = np.where(enabled, np.clip(unlimited_force, force_min, force_max), 0)
    qacc = _solve(inertia, qfrc_actuator + load)
    prediction = momentum + timestep * (qfrc_actuator + load)
    next_history = History(np.where(valid, prediction, 0), timestep.copy(), estimate, valid)
    return Result(momentum, residual, compensation, unlimited_force, qfrc_actuator, qacc, next_history)
