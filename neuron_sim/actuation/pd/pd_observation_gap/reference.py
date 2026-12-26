"""Per-axis observation history for coupled implicit PD."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.implicit_pd_coupled import reference as implicit_pd_coupled


class ObservationState(NamedTuple):
    last_qpos: np.ndarray
    last_qvel: np.ndarray
    age: np.ndarray
    elapsed: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    remaining: np.ndarray


class GapResult(NamedTuple):
    state: ObservationState
    valid: np.ndarray
    predicted: np.ndarray
    enabled: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray


def step(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, timestep, *, valid, max_age,
         recovery_frames, state=None, qfrc_applied=0, force_min=-np.inf, force_max=np.inf):
    """Advance one frame; feed result.state back without modifying it.

    Inertia is (nenv, nv, nv); timestep is scalar or per environment. Other
    inputs broadcast to (nenv, nv). A valid bit covers a finite position and
    velocity pair. Age counts missed frames (-1 before the first sample).
    Through max_age inclusive, extrapolate the last raw sample using the
    sum of missed timesteps. Beyond that, freeze the estimate and disable
    feedback, not dynamics. Unseen slots are disabled with zero history.

    First sample passes through. After a gap, close 1/frames_left of the
    distance from the previous estimate to each new reading, landing on
    the raw pair on frame recovery_frames (0 or 1 means immediate). A new
    gap always predicts from the latest raw pair, not a blended value.
    State qpos/qvel are the estimates; last_qpos/last_qvel are raw history.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if inertia.ndim != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32/64 inertia batch')
    shape = inertia.shape[:2]
    dt = np.asarray(timestep, dtype=dtype)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (shape[0], 1))
    valid = np.broadcast_to(valid, shape)
    if valid.dtype != bool or not np.all(np.isfinite(dt) & (dt > 0)):
        raise ValueError('expected boolean validity and finite positive timestep')
    max_age, recovery_frames = (np.broadcast_to(value, shape) for value in (max_age, recovery_frames))
    for count in (max_age, recovery_frames):
        if count.dtype.kind not in 'iu' or np.any(count < 0) or np.any(count > np.iinfo(np.int64).max):
            raise ValueError('expected nonnegative integer frame counts')
    qpos, qvel = (np.broadcast_to(np.asarray(value, dtype=dtype), shape) for value in (qpos, qvel))
    valid = valid & np.isfinite(qpos) & np.isfinite(qvel)
    if state is None:
        zero = np.zeros(shape, dtype)
        state = ObservationState(zero, zero, np.full(shape, -1, np.int64), zero, zero, zero, np.zeros(shape, np.int64))
    if any(field.shape != shape or field.dtype != expected for field, expected in zip(
            state, (dtype, dtype, np.int64, dtype, dtype, dtype, np.int64), strict=True)):
        raise ValueError('incompatible observation history')

    seen = state.age >= 0
    age = np.where(valid, 0, state.age + seen)
    predicted = ~valid & seen & (age <= max_age)
    elapsed = np.where(seen & ~valid, state.elapsed + dt, 0)
    last_qpos = np.where(valid, qpos, state.last_qpos)
    last_qvel = np.where(valid, qvel, state.last_qvel)
    frames = np.where(state.age > 0, recovery_frames.astype(np.int64), state.remaining)
    remaining = np.where(valid, np.maximum(frames - 1, 0), 0)
    weight = 1 / np.maximum(frames, 1).astype(dtype)

    def estimate(previous, sample, prediction):
        blended = (1 - weight) * previous + weight * sample
        return np.where(valid, np.where(remaining > 0, blended, sample), np.where(predicted, prediction, previous))

    position = estimate(state.qpos, last_qpos, last_qpos + np.where(predicted, elapsed, 0) * last_qvel)
    velocity = estimate(state.qvel, last_qvel, last_qvel)
    history = ObservationState(last_qpos, last_qvel, age, elapsed, position, velocity, remaining)
    enabled = valid | predicted
    forces = implicit_pd_coupled.step(
        inertia, np.where(enabled, position, 0), np.where(enabled, velocity, 0),
        np.where(enabled, target_qpos, 0), np.where(enabled, target_qvel, 0),
        kp, kd, qfrc_applied, dt, force_min, force_max, enabled)
    return GapResult(history, valid, predicted, enabled, *forces)
