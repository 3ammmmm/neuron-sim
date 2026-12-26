"""Implicit pose control in a moving reference frame."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.actuation.pd.pose_implicit_pd import reference as pose_implicit_pd


class RelativeResult(NamedTuple):
    xpos: np.ndarray
    xquat: np.ndarray
    jac: np.ndarray
    velocity: np.ndarray
    error: np.ndarray
    response: np.ndarray
    feedback: np.ndarray
    unlimited_force: np.ndarray
    qfrc_actuator: np.ndarray
    qacc: np.ndarray
    delta_qvel: np.ndarray
    qvel: np.ndarray
    end_velocity: np.ndarray
    valid: np.ndarray


def step(xpos, xquat, jac, ref_xpos, ref_xquat, ref_jac, qvel, mass_response,
         target_xpos, target_xquat, target_vel, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True) -> RelativeResult:
    """Track a frame relative to ref, freezing the relative Jacobian for one step.

    Both world Jacobians store J.T (nenv, nv, 6), origin linear then angular,
    sharing qvel (nenv, nv) and symmetric PSD inverse mass (nenv, nv, nv).
    Poses use unit wxyz quaternions. Targets, gains and twist are in ref axes.
    Returned pose, jac and velocity are relative at entry. Feedback uses the
    unlimited end twist; qacc, delta_qvel, qvel and end_velocity use the actual
    generalized force after clipping once per DOF, without refitting.
    """
    mass = np.asarray(mass_response)
    if mass.ndim != 3 or mass.dtype not in (np.float32, np.float64):
        raise ValueError("Expected a float32/64 inverse mass batch")
    nenv, nv = mass.shape[:2]
    jac, ref_jac, qvel = (np.asarray(value, dtype=mass.dtype) for value in (jac, ref_jac, qvel))
    if jac.shape != (nenv, nv, 6) or ref_jac.shape != jac.shape or qvel.shape != (nenv, nv):
        raise ValueError("Incompatible frame Jacobians or qvel")

    def batch(value, width):
        return np.broadcast_to(np.asarray(value, dtype=mass.dtype), (nenv, width))

    offset = batch(xpos, 3) - batch(ref_xpos, 3)
    reference = batch(ref_xquat, 4)
    rotation = _math.quat_to_mat(reference)
    position = (offset[:, None, :] @ rotation)[:, 0]
    quat = _math.normalize(_math.quat_mul(_math.quat_inv(reference), batch(xquat, 4)))
    linear = jac[..., :3] - ref_jac[..., :3] - np.cross(ref_jac[..., 3:], offset[:, None, :])
    angular = jac[..., 3:] - ref_jac[..., 3:]
    relative = np.concatenate((linear @ rotation, angular @ rotation), axis=-1)
    velocity = (qvel[:, None, :] @ relative)[:, 0]
    result = pose_implicit_pd.step(position, quat, relative, qvel, mass, target_xpos, target_xquat,
                                   target_vel, kp, kd, timestep, force_min, force_max, enabled)
    return RelativeResult(position, quat, relative, velocity, result.error, result.response,
                          result.feedback, result.unlimited_force, result.qfrc_actuator, result.qacc,
                          result.delta_qvel, result.qvel, result.velocity, result.valid)
