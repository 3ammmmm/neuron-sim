"""World-frame implicit orientation feedback at a single end effector."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.actuation.pd.task_position_pd import reference as task_position_pd


class OrientationResult(NamedTuple):
    error: np.ndarray
    response: np.ndarray
    feedback: np.ndarray
    unlimited_force: np.ndarray
    qfrc_actuator: np.ndarray
    qacc: np.ndarray
    angular_acceleration: np.ndarray
    valid: np.ndarray


def _world_error(current, target):
    delta = _math.quat_mul(target, _math.quat_inv(current))
    scalar, vector = delta[:, :1], delta[:, 1:]
    pivot = np.abs(vector).argmax(axis=1, keepdims=True)
    key = np.where(scalar == 0, np.take_along_axis(vector, pivot, axis=1), scalar)
    axis, angle = _math.quat_to_axis_angle(np.where(key < 0, -delta, delta))
    return axis * angle[:, None]


def step(xquat, jacr, qvel, mass_response, target_xquat, target_omega, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True) -> OrientationResult:
    """Freeze J and predict error as log(R_target R_current.T) - dt J v_end.

    Unit wxyz poses broadcast to (nenv, 4). At exactly pi the largest axis
    component is positive (first wins ties). jacr stores J.T (nenv, nv, 3).
    World gains, target spin and enabled broadcast to (nenv, 3); timestep is
    scalar or (nenv,). Symmetric PSD inverse mass (nenv, nv, nv) sets dtype.

    response is J M^-1 J.T. Disabled, gainless and immobile task axes have
    zero feedback. Clip J.T feedback once using joint bounds matching qvel
    (nenv, nv), without refitting. Return actual qacc and J qacc, not Jdot v.
    """
    mass = np.asarray(mass_response)
    dtype = mass.dtype
    if mass.ndim != 3 or dtype not in (np.float32, np.float64):
        raise ValueError("Expected a float32/64 inverse mass batch")
    nenv, nv = mass.shape[:2]
    jacr = np.asarray(jacr, dtype=dtype)
    if jacr.shape != (nenv, nv, 3):
        raise ValueError("Expected jacr with shape (nenv, nv, 3)")
    current, target = (np.broadcast_to(np.asarray(pose, dtype=dtype), (nenv, 4)) for pose in (xquat, target_xquat))
    error = _world_error(current, target)
    lower, upper = (np.broadcast_to(np.asarray(bound, dtype=dtype), (nenv, nv)) for bound in (force_min, force_max))
    if np.any(lower > upper):
        raise ValueError("Expected ordered joint torque limits")
    active = np.broadcast_to(np.asarray(enabled, dtype=bool), error.shape)
    spring, damping = (np.where(active, np.asarray(gain, dtype=dtype), 0) for gain in (kp, kd))
    omega = np.broadcast_to(np.asarray(target_omega, dtype=dtype), error.shape)
    feedback, _, raw, _, valid = task_position_pd.step(
        0, jacr[:, None], qvel, mass, error[:, None], omega[:, None], spring[:, None], damping[:, None], timestep,
    )
    driven = np.any(valid & (jacr != 0), axis=2)
    submitted = np.where(driven, np.clip(raw, lower, upper), 0)
    qacc = mass @ submitted[..., None]
    jac = jacr.swapaxes(1, 2)
    return OrientationResult(error, jac @ mass @ jacr, feedback[:, 0], raw, submitted, qacc[..., 0],
                             (jac @ qacc)[..., 0], valid[:, 0])
