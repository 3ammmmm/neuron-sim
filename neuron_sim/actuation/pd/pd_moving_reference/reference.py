"""World-frame implicit pose tracking of a trajectory on a prescribed frame."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.actuation.pd.pose_implicit_pd import reference as pose_implicit_pd


class MovingReferenceResult(NamedTuple):
    target_xpos: np.ndarray
    target_xquat: np.ndarray
    target_vel: np.ndarray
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


def step(xpos, xquat, jac, ref_xpos, ref_xquat, ref_vel, qvel, mass_response,
         target_xpos, target_xquat, target_vel, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True) -> MovingReferenceResult:
    """Transport a local target sample, then freeze it for pose_implicit_pd.step.

    ref_vel is the world twist at the prescribed reference origin. target_vel
    is the target origin's relative linear and angular velocity in reference
    axes. Twists are linear first, unit quaternions wxyz. Pose and twist inputs
    broadcast to (nenv, 3/4/6). The reference receives no reaction force.

    jac stores world J.T (nenv, nv, 6); gains and axis masks use world axes.
    Return world targets followed by PoseResult fields, including actual end
    twist and pose after clipping the generalized force once per DOF.
    """
    mass = np.asarray(mass_response)
    if mass.ndim != 3 or mass.dtype not in (np.float32, np.float64):
        raise ValueError("Expected a float32/64 inverse mass batch")

    def batch(value, width):
        return np.broadcast_to(np.asarray(value, dtype=mass.dtype), (len(mass), width))

    reference = batch(ref_xquat, 4)
    offset = _math.rotate(batch(target_xpos, 3), reference)
    position = batch(ref_xpos, 3) + offset
    quat = _math.normalize(_math.quat_mul(reference, batch(target_xquat, 4)))
    frame, relative = batch(ref_vel, 6), batch(target_vel, 6)
    linear = frame[:, :3] + np.cross(frame[:, 3:], offset) + _math.rotate(relative[:, :3], reference)
    angular = frame[:, 3:] + _math.rotate(relative[:, 3:], reference)
    velocity = np.concatenate((linear, angular), axis=1)
    result = pose_implicit_pd.step(xpos, xquat, jac, qvel, mass, position, quat, velocity,
                                   kp, kd, timestep, force_min, force_max, enabled)
    return MovingReferenceResult(position, quat, velocity, *result)
