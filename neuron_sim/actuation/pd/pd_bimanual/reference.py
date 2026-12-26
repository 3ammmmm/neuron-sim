"""Two-endpoint implicit PD in world tangent coordinates."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.actuation.pd.implicit_orientation_pd import reference as implicit_orientation_pd
from neuron_sim.actuation.pd.task_position_pd import reference as task_position_pd


class BimanualResult(NamedTuple):
    error: np.ndarray
    jac: np.ndarray
    velocity: np.ndarray
    response: np.ndarray
    unlimited_feedback: np.ndarray
    feedback: np.ndarray
    endpoint_force: np.ndarray
    qfrc_actuator: np.ndarray
    qacc: np.ndarray
    qvel: np.ndarray
    end_velocity: np.ndarray
    valid: np.ndarray


def step(xpos, xquat, jac, qvel, mass_response, target_xpos, target_xquat, target_vel, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True, weight=1, offset=0,
         endpoint_enabled=True) -> BimanualResult:
    """Freeze both world Jacobians and solve common and relative feedback together.

    jac stores origin J.T (nenv, 2, nv, 6), linear then angular. Symmetric PSD
    inverse mass (nenv, nv, nv) sets precision; qvel is (nenv, nv). Endpoint
    poses are origin positions and unit wxyz quaternions. Local offset selects
    the same material point in current and target poses. target_vel is the
    desired world twist at that point. Endpoint vectors broadcast to (nenv, 2,
    width). With one endpoint_enabled, only its unscaled common task remains.

    Task order is mean, right minus left, applied to point twists and pose
    errors (shortest world rotation vectors, not Euler angles). enabled and
    weight broadcast to (nenv, 2); gains and task wrench bounds to (nenv, 2, 6).
    Weight scales both gains. Clip feedback once, then pull it back to origin
    wrenches endpoint_force and advance with those loads. velocity is initial;
    qvel and end_velocity are actual end velocities, not unlimited predictions.
    """
    mass = np.asarray(mass_response)
    dtype = mass.dtype
    if mass.ndim != 3 or mass.shape[1] != mass.shape[2] or dtype not in (np.float32, np.float64):
        raise ValueError("Expected a float32/64 inverse mass batch")
    nenv, nv = mass.shape[:2]
    jac, qvel = (np.asarray(value, dtype=dtype) for value in (jac, qvel))
    if jac.shape != (nenv, 2, nv, 6) or qvel.shape != (nenv, nv) or not nv:
        raise ValueError("Incompatible endpoint Jacobians or qvel")
    if not np.isfinite(mass).all() or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError("Expected finite symmetric inverse mass")
    spectrum = np.linalg.eigvalsh(mass)
    if np.any(spectrum[:, 0] < -nv * np.finfo(dtype).eps * spectrum[:, -1]):
        raise ValueError("Expected positive semidefinite inverse mass")

    def batch(value, *shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, *shape))

    dt = batch(timestep)
    active, sides, weight = (batch(value, 2) for value in (enabled, endpoint_enabled, weight))
    origin, goal, offset = (batch(value, 2, 3) for value in (xpos, target_xpos, offset))
    current, target = (batch(value, 2, 4) for value in (xquat, target_xquat))
    twist, kp, kd, lower, upper = (batch(value, 2, 6) for value in (target_vel, kp, kd, force_min, force_max))
    values = (jac, qvel, dt, weight, origin, goal, offset, current, target, twist, kp, kd)
    if not all(np.isfinite(value).all() for value in values):
        raise ValueError("Expected finite inputs")
    if not all(np.isin(mask, [0, 1]).all() for mask in (active, sides)):
        raise ValueError("Expected binary masks")
    if any(np.any(abs(np.sum(quat * quat, axis=-1) - 1) > 16 * np.finfo(dtype).eps) for quat in (current, target)):
        raise ValueError("Expected unit quaternions")
    if np.any(dt <= 0) or any(np.any(value < 0) for value in (weight, kp, kd)):
        raise ValueError("Expected positive timestep and nonnegative weights and gains")
    if not np.all((lower <= upper) & (lower < np.inf) & (upper > -np.inf)):
        raise ValueError("Expected ordered task force limits")

    arm = _math.rotate(offset, current)
    linear = goal - origin + (_math.rotate(offset, target) - arm)
    angular = implicit_orientation_pd._world_error(current.reshape(-1, 4), target.reshape(-1, 4))
    point_error = np.concatenate((linear, angular.reshape(nenv, 2, 3)), axis=-1)
    point_jac = jac.copy()
    point_jac[..., :3] += np.cross(jac[..., 3:], arm[:, :, None])
    common = sides / np.maximum(sides.sum(axis=1, keepdims=True), 1)
    relative = sides.prod(axis=1, keepdims=True) * np.array([-1, 1], dtype=dtype)
    mix = np.stack((common, relative), axis=1)
    error = mix @ point_error
    task_jac = (mix @ point_jac.reshape(nenv, 2, nv * 6)).reshape(jac.shape)
    rows = task_jac.swapaxes(2, 3).reshape(nenv, 12, nv)
    scale = (active * weight)[..., None]
    tasks = rows.reshape(nenv, 4, 3, nv).swapaxes(2, 3)
    desired, speed, spring, damping, minimum, maximum = (
        value.reshape(nenv, 4, 3) for value in (error, mix @ twist, scale * kp, scale * kd, lower, upper))
    raw, force, submitted, qacc, valid = task_position_pd.step(
        0, tasks, qvel, mass, desired, speed, spring, damping, dt, minimum, maximum)
    feedback = force.reshape(error.shape)
    loads = mix.swapaxes(1, 2) @ feedback
    loads[..., 3:] += np.cross(arm, loads[..., :3])
    end = qvel + dt[:, None] * qacc
    velocity = (rows @ qvel[..., None]).reshape(error.shape)
    end_velocity = (rows @ end[..., None]).reshape(error.shape)
    return BimanualResult(error, task_jac, velocity, rows @ mass @ rows.swapaxes(1, 2), raw.reshape(error.shape),
                          feedback, loads, submitted, qacc, end, end_velocity, valid.reshape(error.shape))
