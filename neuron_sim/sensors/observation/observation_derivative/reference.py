"""Nonuniform backward differences of batched world poses."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class DerivativeState(NamedTuple):
    pos: np.ndarray
    quat: np.ndarray
    time: np.ndarray
    sample_id: np.ndarray
    episode_id: np.ndarray


class DerivativeResult(NamedTuple):
    linvel: np.ndarray
    angvel: np.ndarray
    order: np.ndarray
    used_ids: np.ndarray
    accepted: np.ndarray
    state: DerivativeState


def _rates(pos, quat, time, old_pos, old_quat, old_time):
    dt = (time - old_time)[:, None]
    delta = _math.quat_mul(quat, _math.quat_inv(old_quat))
    pivot = np.argmax(delta != 0, axis=1)
    negative = delta[np.arange(len(delta)), pivot] < 0
    delta[negative] *= -1
    axis, angle = _math.quat_to_axis_angle(delta)
    return (pos - old_pos) / dt, axis * angle[:, None] / dt


def observation_derivative(pos, quat, time, sample_id, episode_id, state=None, *, valid=None) -> DerivativeResult:
    """Estimate world velocities from (N,3) positions and (N,4) wxyz rotations.

    Time, nonnegative sample IDs, episode IDs and optional validity are (N,).
    Pass the previous result's state, or None to start. Each episode change
    clears both slots before processing the frame. Missing/nonfinite poses,
    zero quaternions and non-increasing times do not advance the history.

    State slots and used_ids (prior samples only) are newest first, padded
    with ID -1. First and rejected frames have order 0 and zero velocities.
    Order 2 extrapolates adjacent interval rates from their midpoints to now;
    each world rotation follows the shortest arc (positive first nonzero
    axis component at exactly pi). Inputs are not modified.
    """
    if pos.ndim != 2 or pos.shape[1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError("pos must be a float32 or float64 (N,3) array")
    nenv = len(pos)
    if quat.shape != (nenv, 4) or time.shape != (nenv,) or quat.dtype != pos.dtype or time.dtype != pos.dtype:
        raise ValueError("quat and time must match pos batch and precision")
    for ids in (sample_id, episode_id):
        if ids.shape != (nenv,) or ids.dtype.kind != "i":
            raise ValueError("IDs must be signed integer vectors")
    if np.any(sample_id < 0):
        raise ValueError("sample IDs must be nonnegative")
    valid = np.ones(nenv, bool) if valid is None else np.asarray(valid)
    if valid.shape != (nenv,) or valid.dtype != np.bool_:
        raise ValueError("valid must be a boolean vector")

    if state is None:
        history = DerivativeState(np.zeros((nenv, 2, 3), pos.dtype), np.zeros((nenv, 2, 4), pos.dtype),
                                  np.zeros((nenv, 2), pos.dtype), np.full((nenv, 2), -1, np.int64), episode_id.copy())
    else:
        if state.episode_id.shape != (nenv,):
            raise ValueError("state batch mismatch")
        reset = state.episode_id != episode_id
        history = DerivativeState(*(field.copy() for field in state[:4]), episode_id.copy())
        for field, current in zip(history[:3], (pos, quat, time), strict=True):
            if field.shape != (nenv, 2, *current.shape[1:]) or field.dtype != pos.dtype:
                raise ValueError("state must match pose shape and precision")
            field[reset] = 0
        history.sample_id[reset] = -1

    filled = history.sample_id >= 0
    accepted = valid & np.isfinite(time) & np.isfinite(pos).all(axis=1) & np.isfinite(quat).all(axis=1)
    accepted &= np.any(quat != 0, axis=1) & (~filled[:, 0] | (time > history.time[:, 0]))
    used_ids = np.where(accepted[:, None], history.sample_id, -1)
    order = np.sum(used_ids >= 0, axis=1)
    unit = quat[accepted] / np.max(np.abs(quat[accepted]), axis=1, keepdims=True)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    rotation = np.zeros_like(quat)
    rotation[accepted] = unit

    linvel = np.zeros_like(pos)
    angvel = np.zeros_like(pos)
    first = order >= 1
    second = order == 2
    linvel[first], angvel[first] = _rates(pos[first], rotation[first], time[first],
                                          history.pos[first, 0], history.quat[first, 0], history.time[first, 0])
    previous, older = history.time[second].T
    old_lin, old_ang = _rates(history.pos[second, 0], history.quat[second, 0], previous,
                               history.pos[second, 1], history.quat[second, 1], older)
    weight = ((time[second] - previous) / (time[second] - older))[:, None]
    linvel[second] += weight * (linvel[second] - old_lin)
    angvel[second] += weight * (angvel[second] - old_ang)

    for field, current in zip(history[:4], (pos, rotation, time, sample_id), strict=True):
        field[accepted, 1] = field[accepted, 0]
        field[accepted, 0] = current[accepted]
    return DerivativeResult(linvel, angvel, order, used_ids, accepted, history)
