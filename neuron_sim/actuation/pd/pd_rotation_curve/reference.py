"""Cubic rotation segments and implicit ball-joint tracking."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.actuation.pd.implicit_pd_ball import reference as implicit_pd_ball


class RotationResult(NamedTuple):
    target_qpos: np.ndarray
    target_qvel: np.ndarray
    rotation_error: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    valid: np.ndarray


def _exp(vector):
    half = 0.5 * np.hypot.reduce(vector, axis=-1, keepdims=True)
    scale = np.divide(np.sin(half), 2 * half, out=np.full_like(half, 0.5), where=half != 0)
    return np.concatenate((np.cos(half), scale * vector), axis=-1)


def _sample(start, end, omega0, omega1, time, start_time, end_time):
    duration = end_time - start_time
    if not np.all(np.isfinite(duration) & (duration > 0) & np.isfinite(time)):
        raise ValueError("Expected finite time and positive finite duration")
    fraction = np.clip((time - start_time) / duration, 0, 1)
    remaining = 1 - fraction
    pivot = np.argmax(np.abs(start), axis=1, keepdims=True)
    start = np.where(np.take_along_axis(start, pivot, axis=1) < 0, -start, start)
    delta = implicit_pd_ball._rotation_error(start, end)
    first = _exp(duration * fraction * remaining**2 * omega0)
    middle = _exp(fraction**2 * (1 + 2 * remaining) * delta)
    last = _exp(-duration * fraction**2 * remaining * omega1)
    target = _math.normalize(_math.quat_mul(_math.quat_mul(start, first), _math.quat_mul(middle, last)))
    aligned = np.where(np.sum(target * end, axis=1, keepdims=True) < 0, -end, end)
    target = np.where(time <= start_time, start, np.where(time >= end_time, aligned, target))

    spin = remaining * (1 - 3 * fraction) * omega0
    spin = _math.rotate(spin, _math.quat_inv(middle)) + 6 * fraction * remaining / duration * delta
    spin = _math.rotate(spin, _math.quat_inv(last)) + fraction * (3 * fraction - 2) * omega1
    return target, np.where((time < start_time) | (time > end_time), 0, spin)


def step(inertia, qpos, qvel, time, start_time, end_time, start_qpos, end_qpos, start_qvel, end_qvel,
         kp, kd, timestep, force_min=-np.inf, force_max=np.inf, enabled=True, qfrc_applied=0) -> RotationResult:
    """Sample one segment per environment, then freeze targets for implicit PD.

    SPD inertia (nenv, 3, 3) sets float32/64. Unit wxyz poses broadcast to
    (nenv, 4), vectors to (nenv, 3), times in seconds are scalar or per row.
    Angular velocities are body rates at their respective poses, including
    target_qvel. Only feedback converts the target rate into current axes,
    where gains, loads, limits, error, torques and acceleration are defined.

    Use R0 Exp(T h10 w0) Exp(h01 log(R0.T R1)) Exp(T h11 w1) with cubic
    Hermite bases. Transport each derivative through the factors to its right.
    Make the start's largest-magnitude component positive and follow the
    continuous lift from there. The shortest log uses atan2 down to zero
    (zero vector at identity); at exactly pi its largest absolute component
    is positive, ties x/y/z. Endpoints retain their rates; hold at rest beyond.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if inertia.ndim != 3 or inertia.shape[1:] != (3, 3) or dtype not in (np.float32, np.float64):
        raise ValueError("Expected a float32/64 batch of 3x3 inertia matrices")
    nenv = len(inertia)

    def batch(value, width):
        value = np.asarray(value, dtype=dtype)
        if width == 1 and value.ndim == 1:
            value = value[:, None]
        return np.broadcast_to(value, (nenv, width))

    start, end = batch(start_qpos, 4), batch(end_qpos, 4)
    if not all(np.all(np.isfinite(pose).all(axis=1) & pose.any(axis=1)) for pose in (start, end)):
        raise ValueError("Expected finite nonzero endpoint quaternions")
    target, spin = _sample(start, end, batch(start_qvel, 3), batch(end_qvel, 3),
                           batch(time, 1), batch(start_time, 1), batch(end_time, 1))
    current, _ = implicit_pd_ball._orientation(qpos, nenv, dtype)
    current = _math.normalize(current)
    local = _math.rotate(_math.rotate(spin, target), _math.quat_inv(current))
    feedback = implicit_pd_ball.step(inertia, qpos, qvel, target, local, kp, kd, qfrc_applied, timestep,
                                     force_min, force_max, enabled)
    return RotationResult(target, spin, *feedback)
