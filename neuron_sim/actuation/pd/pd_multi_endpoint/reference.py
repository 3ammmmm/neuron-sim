"""Weighted implicit PD for simultaneous world-frame endpoint tasks."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.implicit_orientation_pd import reference as implicit_orientation_pd
from neuron_sim.actuation.pd.task_position_pd import reference as task_position_pd


class MultiEndpointResult(NamedTuple):
    error: np.ndarray
    response: np.ndarray
    unlimited_feedback: np.ndarray
    unlimited_force: np.ndarray
    qfrc_actuator: np.ndarray
    qacc: np.ndarray
    qvel: np.ndarray
    velocity: np.ndarray
    end_error: np.ndarray
    feedback: np.ndarray
    valid: np.ndarray


def step(xpos, xquat, jac, qvel, mass_response, target_xpos, target_xquat, target_vel, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True, weight=1) -> MultiEndpointResult:
    """Freeze world Jacobians and targets for one step of length h per environment.

    jac is (nenv, ntask, nv, 6), storing J.T, translation before rotation.
    Positions, unit wxyz quaternions and twists/gains broadcast to (nenv, ntask,
    3/4/6). weight and enabled broadcast to (nenv, ntask); use zero gains to
    mask individual axes. Bounds broadcast to qvel's shape (nenv, nv).
    Symmetric PSD inverse mass (nenv, nv, nv) sets precision. Zero rows denote
    fixed DoFs: no submitted drive or velocity change on those coordinates.

    response is the full endpoint-major J M^-1 J.T. Repeated rows need no
    inverse of this matrix: the implicit system includes an identity term.
    Solve f = weight * (kp * (error - h J v_end) + kd * (target_vel - J v_end)).
    Clip summed J.T f once; recompute velocity, linearized end_error and feedback
    from the submitted drive, without applying that feedback a second time.
    Invalid inputs reject the batch; inactive or immobile axes give zero force.
    """
    mass = np.asarray(mass_response)
    dtype = mass.dtype
    if mass.ndim != 3 or mass.shape[1] != mass.shape[2] or dtype not in (np.float32, np.float64):
        raise ValueError("Expected float32/64 inverse mass (nenv, nv, nv)")
    nenv, nv = mass.shape[:2]
    jac = np.asarray(jac, dtype=dtype)
    qvel = np.asarray(qvel, dtype=dtype)
    if jac.ndim != 4 or jac.shape[0] != nenv or jac.shape[2:] != (nv, 6) or qvel.shape != (nenv, nv):
        raise ValueError("Incompatible jac or qvel shape")
    ntask = jac.shape[1]
    if not nv or not ntask or not np.isfinite(mass).all() or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError("Expected nonempty tasks and finite symmetric inverse mass")
    spectrum = np.linalg.eigvalsh(mass)
    if np.any(spectrum[:, 0] < -nv * np.finfo(dtype).eps * spectrum[:, -1]):
        raise ValueError("Expected positive semidefinite inverse mass")

    def batch(value, *shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, *shape))

    lower, upper = batch(force_min, nv), batch(force_max, nv)
    if not np.all((lower <= upper) & (lower < np.inf) & (upper > -np.inf)):
        raise ValueError("Expected ordered generalized force bounds")
    dt = batch(timestep)
    weight = batch(weight, ntask)
    enabled = np.broadcast_to(enabled, weight.shape)
    position, target = batch(xpos, ntask, 3), batch(target_xpos, ntask, 3)
    current, goal = (batch(value, ntask, 4).reshape(-1, 4) for value in (xquat, target_xquat))
    target_vel, kp, kd = (batch(value, ntask, 6) for value in (target_vel, kp, kd))
    values = (jac, qvel, position, target, current, goal, target_vel, kp, kd, weight, dt)
    if not all(np.isfinite(value).all() for value in values) or not np.isin(enabled, [False, True]).all():
        raise ValueError("Expected finite task data and binary enabled mask")
    if np.any(dt <= 0) or any(np.any(value < 0) for value in (weight, kp, kd)):
        raise ValueError("Expected positive timestep and nonnegative gains and weights")
    for quat in (current, goal):
        if np.any(np.abs(np.sum(quat * quat, axis=1) - 1) > 16 * np.finfo(dtype).eps):
            raise ValueError("Expected unit quaternions")

    rotation = implicit_orientation_pd._world_error(current, goal).reshape(nenv, ntask, 3)
    error = np.concatenate((target - position, rotation), axis=2)
    scale = np.where(enabled, weight, 0)[..., None]
    spring, damping = scale * kp, scale * kd
    tasks = jac.swapaxes(1, 2).reshape(nenv, nv, 2 * ntask, 3).swapaxes(1, 2)
    params = (value.reshape(nenv, 2 * ntask, 3) for value in (error, target_vel, spring, damping))
    force, _, raw, _, valid = task_position_pd.step(0, tasks, qvel, mass, *params, dt)
    valid = valid.reshape(error.shape)
    driven = np.any(valid[:, :, None, :] & (jac != 0), axis=(1, 3)) & (mass.diagonal(axis1=1, axis2=2) > 0)
    submitted = np.where(driven, np.clip(raw, lower, upper), 0)
    qacc = (mass @ submitted[..., None])[..., 0]
    end = qvel + dt[:, None] * qacc
    rows = jac.swapaxes(2, 3).reshape(nenv, 6 * ntask, nv)
    velocity = (rows @ end[..., None]).reshape(error.shape)
    end_error = error - dt[:, None, None] * velocity
    feedback = np.where(valid, spring * end_error + damping * (target_vel - velocity), 0)
    return MultiEndpointResult(error, rows @ mass @ rows.swapaxes(1, 2), force.reshape(error.shape), raw,
                               submitted, qacc, end, velocity, end_error, feedback, valid)
