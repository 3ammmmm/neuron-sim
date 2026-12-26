"""Implicit ball-joint feedback in the current joint's tangent frame."""

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.actuation.pd.implicit_pd_coupled import reference as implicit_pd_coupled


def _orientation(value, nenv, dtype):
    """Rescale by powers of two to bound products without rounding unit normalization."""
    quat = np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, 4))
    scale = np.max(np.abs(quat), axis=1, keepdims=True)
    valid = np.isfinite(scale) & (scale > 0)
    exponent = np.frexp(scale)[1]
    return np.ldexp(quat, -exponent, out=np.zeros_like(quat), where=valid), valid


def _rotation_error(current, target):
    relative = _math.quat_mul(_math.quat_inv(current), target)
    scalar, vector = relative[:, :1], relative[:, 1:]
    pivot = np.argmax(np.abs(vector), axis=1, keepdims=True)
    sign_key = np.where(scalar == 0, np.take_along_axis(vector, pivot, axis=1), scalar)
    vector = np.where(sign_key < 0, -vector, vector)
    length = np.hypot.reduce(vector, axis=1, keepdims=True)
    angle = 2 * np.arctan2(length, np.abs(scalar))
    return vector * np.divide(angle, length, out=np.zeros_like(angle), where=length > 0)


def step(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True):
    """Return (rotation_error, unlimited_force, actuator_force, qacc, valid).

    Inertia is a float32/64 SPD batch (nenv, 3, 3). Positions broadcast to
    (nenv, 4) in wxyz order. All vectors and the boolean drive mask broadcast
    to (nenv, 3) in current local axes; timestep is scalar or per environment.
    Error is log(R_current.T @ R_target), unchanged by either quaternion sign
    or nonzero scale. When the computed relative scalar is exactly zero
    (a half turn), the largest absolute axis component is positive
    (ties prefer x, then y, then z). Zero or nonfinite quaternions give zero
    error and invalidate all axes; otherwise valid equals enabled per axis.

    Freeze the tangent frame and targets during the step: predicted error is
    rotation_error - timestep * end_velocity. Clip feedback once, then solve
    with original inertia and external torque, including on inactive axes.
    """
    inertia = np.asarray(inertia)
    if inertia.ndim != 3 or inertia.shape[1:] != (3, 3) or inertia.dtype not in (np.float32, np.float64):
        raise ValueError("Expected a float32 or float64 batch of 3x3 inertia matrices")
    current, current_ok = _orientation(qpos, len(inertia), inertia.dtype)
    target, target_ok = _orientation(target_qpos, len(inertia), inertia.dtype)
    error = _rotation_error(current, target)
    valid = np.broadcast_to(np.asarray(enabled, dtype=bool), error.shape) & current_ok & target_ok
    raw, torque, qacc = implicit_pd_coupled.step(
        inertia, 0, qvel, error, target_qvel, kp, kd, qfrc_applied, timestep, force_min, force_max, valid,
    )
    return error, raw, torque, qacc, valid
