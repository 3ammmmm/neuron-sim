"""One batched gyro prediction and gravity-only attitude update."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class GravityAttitudeResult(NamedTuple):
    quat: np.ndarray
    bias: np.ndarray
    innovation: np.ndarray
    weight: np.ndarray
    gyro_used: np.ndarray
    gravity_used: np.ndarray


def _mask(value, count, default):
    if value is None:
        return np.full(count, default, dtype=bool)
    value = np.asarray(value)
    if value.shape != (count,) or value.dtype != np.bool_:
        raise ValueError("expected a boolean vector per environment")
    return value


def _bounded_update(bias, delta, limit):
    """Stop the entire increment at the first axis limit, preserving its direction."""
    room = limit - np.sign(delta) * bias
    scale = np.ones_like(delta)
    np.divide(room, np.abs(delta), out=scale, where=np.abs(delta) > room)
    return np.clip(bias + delta * scale.min(axis=1, keepdims=True), -limit, limit)


def gravity_attitude_fusion(
    quat, bias, gyro, specific_force, gravity, dt, *, gyro_valid=None, force_valid=None, reset=None,
    kp=2.0, ki=0.1, bias_limit=1.0,
) -> GravityAttitudeResult:
    """Advance body-to-world wxyz quaternions (E,4) and body gyro biases (E,3).

    Gyro (rad/s) and specific force are body vectors; gravity is a world
    vector. All vectors are (E,3) with the quaternion precision. dt in seconds
    is scalar or (E,). Boolean (E,) reset starts from identity and zero bias
    before processing this sample. Zero dt holds state.

    Missing/nonfinite gyro skips prediction and bias learning. Missing force,
    zero gravity or >=50% magnitude mismatch skips gravity feedback. Weight
    falls linearly from one to zero. Innovation is the unweighted body-frame
    cross product of measured and predicted up, zero when rejected. Feedback
    rates are kp * weight * innovation and -ki * weight * innovation for
    attitude and bias respectively. bias_limit bounds each component in rad/s.
    """
    if quat.ndim != 2 or quat.shape[1] != 4 or quat.dtype not in (np.float32, np.float64):
        raise ValueError("quat must be a float32 or float64 (E,4) array")
    count, dtype = len(quat), quat.dtype
    for vector in (bias, gyro, specific_force, gravity):
        if vector.shape != (count, 3) or vector.dtype != dtype:
            raise ValueError("vectors must be (E,3) with quaternion precision")
    dt = np.asarray(dt, dtype=dtype)
    if dt.shape not in ((), (count,)) or not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError("dt must be nonnegative and finite, scalar or (E,)")
    gains = np.asarray([kp, ki, bias_limit], dtype=dtype)
    if gains.shape != (3,) or not np.all(np.isfinite(gains) & (gains >= 0)):
        raise ValueError("gains and bias_limit must be finite nonnegative scalars")
    kp, ki, bias_limit = gains
    reset = _mask(reset, count, False)[:, None]
    quat = np.where(reset, np.array([1, 0, 0, 0], dtype=dtype), quat)
    bias = np.where(reset, 0, bias)
    length = _math.norm(quat)
    if not np.all(np.isfinite(length) & (length >= 1e-15)) or not np.all(np.abs(bias) <= bias_limit):
        raise ValueError("expected finite nonzero quaternions and in-range biases")

    gyro_used = _mask(gyro_valid, count, True) & np.isfinite(gyro).all(axis=1) & (dt > 0)
    rate = np.where(gyro_used[:, None], gyro, bias) - bias
    predicted = _math.normalize(_math.quat_integrate(quat, rate, dt))

    available = _mask(force_valid, count, True) & (dt > 0)
    available &= np.isfinite(specific_force).all(axis=1) & np.isfinite(gravity).all(axis=1)
    measured, strength = _math.normalize_with_norm(np.where(available[:, None], specific_force, 0))
    up, magnitude = _math.normalize_with_norm(np.where(available[:, None], -gravity, 0))
    usable = (magnitude >= 1e-15) & (strength >= 1e-15)
    relative = strength / np.where(usable, magnitude, 1)
    weight = np.where(usable, np.maximum(0, 1 - 2 * np.abs(relative - 1)), 0)
    gravity_used = weight > 0
    expected = _math.rotate(up, _math.quat_inv(predicted))
    innovation = np.where(gravity_used[:, None], np.cross(measured, expected), 0)
    feedback = weight[:, None] * innovation
    correction = kp * feedback
    corrected = _math.normalize(_math.quat_integrate(predicted, correction, dt))
    flip = np.sum(corrected * quat, axis=1, keepdims=True) < 0
    moving = np.any(rate != 0, axis=1) | np.any(correction != 0, axis=1)
    advance = moving | ((dt > 0) & (np.abs(length - 1) > np.finfo(dtype).eps))
    result = np.where(advance[:, None], np.where(flip, -corrected, corrected), quat)
    delta = -np.where(gyro_used, ki * dt, 0)[:, None] * feedback
    return GravityAttitudeResult(result, _bounded_update(bias, delta, bias_limit), innovation,
                                 weight, gyro_used, gravity_used)
