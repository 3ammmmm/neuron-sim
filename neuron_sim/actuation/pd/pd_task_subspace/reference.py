"""Implicit endpoint PD on a per-step selection of task-frame axes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.actuation.pd.implicit_orientation_pd import reference as implicit_orientation_pd
from neuron_sim.actuation.pd.task_position_pd import reference as task_position_pd


class SubspaceResult(NamedTuple):
    error: np.ndarray
    velocity_error: np.ndarray
    jac: np.ndarray
    response: np.ndarray
    feedback: np.ndarray
    task_force: np.ndarray
    qfrc_actuator: np.ndarray
    qacc: np.ndarray
    qvel: np.ndarray
    valid: np.ndarray


def step(xpos, xquat, jac, qvel, mass_response, target_xpos, target_xquat, target_vel,
         task_xquat, active, kp, kd, timestep, force_min=-np.inf, force_max=np.inf) -> SubspaceResult:
    """Freeze the endpoint Jacobian and task basis for one implicit step.

    World poses use unit wxyz quaternions. World twist and J.T (nenv, nv, 6)
    are linear then angular at the endpoint. task_xquat rotates task to world;
    active, gains and force limits broadcast to (nenv, 6) in these local axes.
    Symmetric PSD inverse mass (nenv, nv, nv) sets the computation dtype.

    Projected errors, J.T and mobility keep six slots with free axes zeroed.
    feedback is the coupled unlimited solution. Clip once in task coordinates
    before mapping task_force to joints; qvel is the resulting end velocity.
    """
    mass = np.asarray(mass_response)
    if mass.ndim != 3 or mass.dtype not in (np.float32, np.float64):
        raise ValueError("Expected a float32/64 inverse mass batch")
    nenv, nv = mass.shape[:2]
    jac = np.asarray(jac, dtype=mass.dtype)
    qvel = np.asarray(qvel, dtype=mass.dtype)
    if jac.shape != (nenv, nv, 6) or qvel.shape != (nenv, nv):
        raise ValueError("Incompatible jac or qvel shape")

    def batch(value, width):
        return np.broadcast_to(np.asarray(value, dtype=mass.dtype), (nenv, width))

    rotation = _math.quat_to_mat(batch(task_xquat, 4))
    selected = np.broadcast_to(np.asarray(active, dtype=bool), (nenv, 6))

    def project(rows):
        local = np.concatenate((rows[..., :3] @ rotation, rows[..., 3:] @ rotation), axis=-1)
        return np.where(selected[:, None, :], local, 0)

    angular = implicit_orientation_pd._world_error(batch(xquat, 4), batch(target_xquat, 4))
    world_error = np.concatenate((batch(target_xpos, 3) - batch(xpos, 3), angular), axis=1)
    error = project(world_error[:, None])[:, 0]
    target = project(batch(target_vel, 6)[:, None])[:, 0]
    projected = project(jac)
    velocity_error = target - (qvel[:, None] @ projected)[:, 0]
    response = projected.swapaxes(1, 2) @ mass @ projected
    tasks = projected.reshape(nenv, nv, 2, 3).swapaxes(1, 2)
    spring, damping, lower, upper = (batch(value, 6).reshape(nenv, 2, 3)
                                     for value in (kp, kd, force_min, force_max))
    dt = np.broadcast_to(np.asarray(timestep, dtype=mass.dtype), (nenv,))
    feedback, force, qfrc, qacc, valid = task_position_pd.step(
        0, tasks, qvel, mass, error.reshape(nenv, 2, 3), target.reshape(nenv, 2, 3),
        spring, damping, dt, lower, upper)
    return SubspaceResult(error, velocity_error, projected, response, feedback.reshape(nenv, 6),
                          force.reshape(nenv, 6), qfrc, qacc, qvel + dt[:, None] * qacc, valid.reshape(nenv, 6))
