"""Implicit feedback from multiple observations of one Cartesian task."""

from typing import NamedTuple

import numpy as np


class FusionResult(NamedTuple):
    unlimited_feedback: np.ndarray
    unlimited_force: np.ndarray
    qfrc_actuator: np.ndarray
    qacc: np.ndarray
    qvel: np.ndarray
    velocity: np.ndarray
    end_error: np.ndarray
    feedback: np.ndarray


def _check_psd(matrix):
    if not np.isfinite(matrix).all() or not np.array_equal(matrix, matrix.swapaxes(-1, -2)):
        raise ValueError("Expected finite symmetric matrices")
    spectrum = np.linalg.eigvalsh(matrix)
    if np.any(spectrum[..., 0] < -matrix.shape[-1] * np.finfo(matrix.dtype).eps * spectrum[..., -1]):
        raise ValueError("Expected positive semidefinite matrices")


def step(xpos, jacp, qvel, mass_response, target_xpos, target_vel, kp, kd, timestep, confidence,
         force_min=-np.inf, force_max=np.inf, enabled=True) -> FusionResult:
    """Freeze J and targets; each source contributes C[kp (target - xpos - h u) + kd (target_vel - u)].

    mass_response (nenv, nv, nv) sets precision. jacp stores J.T (nenv, nv, 3),
    qvel and generalized bounds are (nenv, nv), xpos is (nenv, 3), h is per environment.
    target_xpos (nenv, nsource, 3) defines the source axis. target_vel broadcasts
    to that shape, scalar gains and enabled to its first two axes, PSD confidence
    to (nenv, nsource, 3, 3). Omit immobile Cartesian axes from both sides of C.

    unlimited_feedback uses the common implicit velocity u; unlimited_force is
    its summed generalized projection. Clip once, then report actual acceleration,
    end velocities, source errors and feedback without resubmitting the latter.
    """
    mass = np.asarray(mass_response)
    dtype = mass.dtype
    if mass.ndim != 3 or mass.shape[1] != mass.shape[2] or not mass.shape[1] or dtype not in (np.float32, np.float64):
        raise ValueError("Expected float32/64 inverse mass (nenv, nv, nv)")
    nenv, nv = mass.shape[:2]
    jacp, qvel, target = (np.asarray(value, dtype=dtype) for value in (jacp, qvel, target_xpos))
    if jacp.shape != (nenv, nv, 3) or qvel.shape != (nenv, nv):
        raise ValueError("Incompatible jacp or qvel shape")
    if target.ndim != 3 or target.shape[::2] != (nenv, 3) or not target.shape[1]:
        raise ValueError("Expected target_xpos (nenv, nsource, 3)")
    sources = target.shape[:2]

    def batch(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    xpos = batch(xpos, (nenv, 3))
    target_vel = batch(target_vel, target.shape)
    confidence = batch(confidence, (*sources, 3, 3))
    kp, kd = (batch(value, sources)[..., None] for value in (kp, kd))
    enabled = np.broadcast_to(enabled, sources)
    dt = batch(timestep, (nenv,))[:, None]
    lower, upper = (batch(value, qvel.shape) for value in (force_min, force_max))
    _check_psd(mass)
    _check_psd(confidence)
    if not all(np.isfinite(value).all() for value in (xpos, jacp, qvel, target, target_vel, kp, kd, dt)):
        raise ValueError("Expected finite task inputs")
    if np.any(dt <= 0) or np.any(kp < 0) or np.any(kd < 0) or not np.isin(enabled, [False, True]).all():
        raise ValueError("Expected positive timestep, nonnegative gains and binary enabled mask")
    if not np.all((lower <= upper) & (lower < np.inf) & (upper > -np.inf)):
        raise ValueError("Expected ordered generalized force bounds")

    jac = jacp.swapaxes(1, 2)
    mobility = jac @ mass @ jacp
    mobile = mobility.diagonal(axis1=1, axis2=2)[:, None, :] > 0
    active = enabled[..., None] & mobile
    weight = np.where(active[..., :, None] & active[..., None, :], confidence, 0)
    error = target - xpos[:, None, :]
    horizon = dt[:, None, :]

    def feedback(velocity):
        drive = kp * (error - horizon * velocity) + kd * (target_vel - velocity)
        return (weight @ drive[..., None])[..., 0]

    initial = jac @ qvel[..., None]
    slope = (weight * (kd + horizon * kp)[..., None]).sum(axis=1)
    advance = dt[..., None] * mobility
    system = np.eye(3, dtype=dtype) + advance @ slope
    rhs = advance @ feedback(initial.swapaxes(1, 2)).sum(axis=1)[..., None]
    predicted = initial + np.linalg.solve(system, rhs)
    contributions = feedback(predicted.swapaxes(1, 2))
    raw = (jacp @ contributions.sum(axis=1)[..., None])[..., 0]
    driven = np.any(jacp @ slope != 0, axis=2) & (mass.diagonal(axis1=1, axis2=2) > 0)
    submitted = np.where(driven, np.clip(raw, lower, upper), 0)
    qacc = (mass @ submitted[..., None])[..., 0]
    end = qvel + dt * qacc
    velocity = (jac @ end[..., None])[..., 0]
    return FusionResult(contributions, raw, submitted, qacc, end, velocity,
                        error - horizon * velocity[:, None, :], feedback(velocity[:, None, :]))
