"""Target-frame tracking errors and duration-weighted component statistics."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class TrajectoryErrorState(NamedTuple):
    duration: np.ndarray
    squared_integral: np.ndarray
    max_abs: np.ndarray


class TrajectoryErrorView(NamedTuple):
    error: np.ndarray
    rms: np.ndarray
    state: TrajectoryErrorState


def trajectory_error_view(xpos, xquat, velocity, target_xpos, target_xquat, target_velocity,
                          dt, valid, *, state=None, reset_ids=()) -> TrajectoryErrorView:
    """Compare one synchronized frame without modifying inputs.

    World positions (E,3), wxyz orientations (E,4), world velocities at
    the respective origins (E,6; linear then angular) and dt (E,) share
    float32 or float64 precision. valid is a boolean vector of length E.
    Error, RMS and component statistics are (E,12): position, rotation
    vector in radians, linear and angular velocity, actual relative to target.

    Pass back state to continue. Reset precedes sampling. Invalid rows
    report zero error; only valid positive durations contribute to history.
    """
    if xpos.ndim != 2 or xpos.dtype not in (np.float32, np.float64):
        raise ValueError("xpos must be a float32 or float64 matrix")
    nenv, dtype = len(xpos), xpos.dtype
    for field, width in ((xpos, 3), (xquat, 4), (velocity, 6),
                         (target_xpos, 3), (target_xquat, 4), (target_velocity, 6)):
        if field.shape != (nenv, width) or field.dtype != dtype:
            raise ValueError("pose and velocity must match batch, width and precision")
    if valid.shape != (nenv,) or valid.dtype != np.bool_:
        raise ValueError("valid must be a boolean vector per environment")
    if dt.shape != (nenv,) or dt.dtype != dtype:
        raise ValueError("dt must match batch and precision")
    weight = np.where(valid, dt, 0)
    if np.any(~np.isfinite(weight) | (weight < 0)):
        raise ValueError("valid durations must be finite and nonnegative")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError("reset_ids must be an integer sequence")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("reset_ids outside batch")
    ids = ids.astype(np.intp, copy=False)

    error = np.zeros((nenv, 12), dtype)
    inverse = _math.quat_inv(_math.normalize(target_xquat[valid]))
    relative = _math.quat_mul(inverse, _math.normalize(xquat[valid]))
    pivot = np.argmax(np.abs(relative[:, 1:]), axis=1) + 1
    reverse = (relative[:, 0] < 0) | ((relative[:, 0] == 0) & (relative[np.arange(len(relative)), pivot] < 0))
    axis, angle = _math.quat_to_axis_angle(np.where(reverse[:, None], -relative, relative))
    offset = xpos[valid] - target_xpos[valid]
    target = target_velocity[valid]
    delta = velocity[valid] - target
    linear = delta[:, :3] - np.cross(target[:, 3:], offset)
    error[valid, :3] = _math.rotate(offset, inverse)
    error[valid, 3:6] = axis * angle[:, None]
    error[valid, 6:9] = _math.rotate(linear, inverse)
    error[valid, 9:] = _math.rotate(delta[:, 3:], inverse)

    if state is None:
        duration, integral, peak = np.zeros_like(dt), np.zeros_like(error), np.zeros_like(error)
    else:
        for field, shape in zip(state, (dt.shape, error.shape, error.shape), strict=True):
            if field.shape != shape or field.dtype != dtype:
                raise ValueError("history must match batch, width and precision")
        duration, integral, peak = (field.copy() for field in state)
        duration[ids] = integral[ids] = peak[ids] = 0
    duration += weight
    active = weight > 0
    integral[active] += weight[active, None] * np.square(error[active])
    peak[active] = np.maximum(peak[active], np.abs(error[active]))
    rms = np.sqrt(integral / np.where(duration > 0, duration, 1)[:, None])
    return TrajectoryErrorView(error, rms, TrajectoryErrorState(duration, integral, peak))
