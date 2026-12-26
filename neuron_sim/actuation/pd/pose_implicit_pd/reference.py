"""Coupled world-frame pose feedback for one frozen-Jacobian step."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.actuation.pd.implicit_orientation_pd import reference as implicit_orientation_pd
from neuron_sim.actuation.pd.task_position_pd import reference as task_position_pd


class PoseResult(NamedTuple):
    error: np.ndarray
    response: np.ndarray
    feedback: np.ndarray
    unlimited_force: np.ndarray
    qfrc_actuator: np.ndarray
    qacc: np.ndarray
    delta_qvel: np.ndarray
    qvel: np.ndarray
    velocity: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    valid: np.ndarray


def step(xpos, xquat, jac, qvel, mass_response, target_xpos, target_xquat, target_vel, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True) -> PoseResult:
    """Solve f = kp (error - dt J v_end) + kd (target_vel - J v_end).

    jac stores J.T (nenv, nv, 6), linear then angular in world coordinates.
    Symmetric PSD inverse mass (nenv, nv, nv) determines float32/64 precision.
    Positions and unit wxyz quaternions broadcast to (nenv, 3/4); target twist,
    gains and enabled to (nenv, 6); bounds to qvel's (nenv, nv); dt to (nenv,).

    error and response (J M^-1 J.T) are start-of-step quantities. Zero-gain,
    disabled and immobile axes give no feedback. Clip J.T f once without
    refitting. qvel, world velocity, xpos and xquat are actual end states
    under that submitted force, not the unlimited solve's prediction.
    """
    mass = np.asarray(mass_response)
    dtype = mass.dtype
    if mass.ndim != 3 or dtype not in (np.float32, np.float64):
        raise ValueError("Expected a float32/64 inverse mass batch")
    nenv, nv = mass.shape[:2]
    jac = np.asarray(jac, dtype=dtype)
    if jac.shape != (nenv, nv, 6):
        raise ValueError("Expected jac with shape (nenv, nv, 6)")

    def batch(value, width):
        return np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, width))

    lower, upper = batch(force_min, nv), batch(force_max, nv)
    if np.any(lower > upper):
        raise ValueError("Expected ordered generalized force limits")
    dt = np.broadcast_to(np.asarray(timestep, dtype=dtype), (nenv,))
    qvel = np.asarray(qvel, dtype=dtype)
    position, quat = batch(xpos, 3), batch(xquat, 4)
    rotation = implicit_orientation_pd._world_error(quat, batch(target_xquat, 4))
    error = np.concatenate((batch(target_xpos, 3) - position, rotation), axis=1)
    active = np.broadcast_to(np.asarray(enabled, dtype=bool), error.shape)
    spring, damping = (np.where(active, batch(gain, 6), 0) for gain in (kp, kd))
    tasks = jac.reshape(nenv, nv, 2, 3).swapaxes(1, 2)
    targets = (value.reshape(nenv, 2, 3) for value in (error, batch(target_vel, 6), spring, damping))
    feedback, _, raw, _, valid = task_position_pd.step(0, tasks, qvel, mass, *targets, dt)
    valid = valid.reshape(nenv, 6)
    driven = np.any(valid[:, None, :] & (jac != 0), axis=2)
    submitted = np.where(driven, np.clip(raw, lower, upper), 0)
    qacc = (mass @ submitted[..., None])[..., 0]
    delta = dt[:, None] * qacc
    end = qvel + delta
    transpose = jac.swapaxes(1, 2)
    velocity = (transpose @ end[..., None])[..., 0]
    axis, speed = _math.normalize_with_norm(velocity[:, 3:])
    increment = _math.axis_angle_to_quat(axis, dt * speed)
    next_quat = _math.normalize(_math.quat_mul(increment, quat))
    return PoseResult(error, transpose @ mass @ jac, feedback.reshape(nenv, 6), raw, submitted, qacc,
                      delta, end, velocity, position + dt[:, None] * velocity[:, :3], next_quat, valid)
