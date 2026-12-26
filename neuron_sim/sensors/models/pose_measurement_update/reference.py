"""Batched, single-linearization pose observation update."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math


class PoseUpdate(NamedTuple):
    pos: np.ndarray
    quat: np.ndarray
    covariance: np.ndarray
    used: np.ndarray
    history_time: np.ndarray
    failed: np.ndarray


def _finite(vector):
    return np.isfinite(vector).all(axis=-1)


def _factor(matrix):
    lower, failed = _chol.factor(matrix)
    failed |= ~np.isfinite(lower).all(axis=(1, 2))
    failed |= (matrix != matrix.swapaxes(-1, -2)).any(axis=(1, 2))
    return lower, failed


def _valid_quat(quat):
    length = _math.norm(quat)
    return np.isfinite(length) & (length >= 1e-15)


@np.errstate(invalid="ignore", over="ignore", divide="ignore")
def pose_measurement_update(
    pos, quat, covariance, time, meas_pos, meas_quat, linvel, angvel, meas_time, noise,
    *, max_age, valid=None, history_time=None,
) -> PoseUpdate:
    """Fuse asynchronous measurements into an observation prior already at time[E].

    pos[E,3], quat[E,4] (wxyz), covariance[E,6,6]. Source arrays add an
    axis S after E; linvel is world and angvel local. meas_time[E,S] must
    exceed history_time (default -inf) and age must be in [0, max_age].
    valid[E,S,2] selects position and rotation separately (default both).
    used[E,S] advances history to the sample time if either part commits.

    noise[E,6*S,6*S] is joint covariance at the target time, source-major
    in the same chart as the prior and output: world position difference,
    then local rotation vector about the prior. Prior and selected noise
    must be symmetric positive definite. A failed solve rolls back the row.
    All floating arrays share float32 or float64 precision.
    """
    envs, sources = meas_time.shape
    width = 6 * sources
    dtype = pos.dtype
    if dtype not in (np.float32, np.float64) or not np.isscalar(max_age) or not max_age >= 0:
        raise ValueError("Expected float32/float64 poses and a nonnegative scalar max_age")
    if history_time is None:
        history_time = np.full_like(meas_time, -np.inf)
    if valid is None:
        valid = np.ones((envs, sources, 2), bool)
    if valid.shape != (envs, sources, 2) or valid.dtype != bool:
        raise ValueError("Expected boolean valid[E,S,2]")
    for array, tail in (
        (pos, (3,)), (quat, (4,)), (covariance, (6, 6)), (time, ()),
        (meas_pos, (sources, 3)), (meas_quat, (sources, 4)), (linvel, (sources, 3)),
        (angvel, (sources, 3)), (meas_time, (sources,)), (history_time, (sources,)),
        (noise, (width, width)),
    ):
        if array.shape != (envs, *tail) or array.dtype != dtype:
            raise ValueError(f"Expected {dtype} array of shape {(envs, *tail)}")

    age = time[:, None] - meas_time
    fresh = np.isfinite(age) & (age >= 0) & (age <= max_age) & (meas_time > history_time)
    predicted = meas_pos + age[..., None] * linvel
    rotation = _math.quat_integrate(meas_quat, angvel, age)
    use_pos = fresh & valid[..., 0] & _finite(predicted)
    use_rot = fresh & valid[..., 1] & _valid_quat(rotation) & _valid_quat(meas_quat)
    active = np.repeat(np.stack((use_pos, use_rot), axis=-1), 3, axis=-1).reshape(envs, width)

    base = _math.normalize(quat)
    relative = _math.quat_mul(_math.quat_inv(base[:, None]), rotation)
    pivot = np.argmax(relative != 0, axis=-1, keepdims=True)
    relative = np.where(np.take_along_axis(relative, pivot, axis=-1) < 0, -relative, relative)
    axis, angle = _math.quat_to_axis_angle(relative)
    residual = np.concatenate((predicted - pos[:, None], axis * angle[..., None]), axis=-1)
    residual = np.where(active, residual.reshape(envs, width), 0)

    identity = np.eye(6, dtype=dtype)
    design = np.tile(identity, (sources, 1)) * active[..., None]
    selected = np.where(active[:, :, None] & active[:, None, :], noise, np.eye(width, dtype=dtype))
    _, failed = _factor(covariance)
    _, bad_noise = _factor(selected)
    cross = design @ covariance
    innovation = cross @ design.swapaxes(1, 2) + selected
    lower, singular = _factor(innovation)
    gain = _chol.solve(lower, cross).swapaxes(1, 2)
    delta = (gain @ residual[..., None])[..., 0]
    remaining = identity - gain @ design
    posterior = remaining @ covariance @ remaining.swapaxes(1, 2) + gain @ selected @ gain.swapaxes(1, 2)
    posterior = (posterior + posterior.swapaxes(1, 2)) * 0.5
    new_pos = pos + delta[:, :3]
    new_quat = _math.quat_integrate(base, delta[:, 3:], 1)

    candidates = use_pos | use_rot
    failed |= bad_noise | singular | ~_finite(new_pos) | ~_valid_quat(new_quat) | ~_valid_quat(quat)
    failed |= ~np.isfinite(posterior).all(axis=(1, 2))
    failed &= candidates.any(axis=1)
    used = candidates & ~failed[:, None]
    commit = used.any(axis=1)[:, None]
    return PoseUpdate(
        np.where(commit, new_pos, pos), np.where(commit, new_quat, quat),
        np.where(commit[..., None], posterior, covariance), used,
        np.where(used, meas_time, history_time), failed,
    )
