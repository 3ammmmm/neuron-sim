"""Timestamped scalar-joint feedback with constant-velocity extrapolation."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.implicit_pd_coupled import reference as implicit_pd_coupled
from neuron_sim.sensors.observation.observation_history.reference import observation_history


class History(NamedTuple):
    ring: np.ndarray
    cursor: np.ndarray
    length: np.ndarray


class Result(NamedTuple):
    history: History
    index: np.ndarray
    measurement_time: np.ndarray
    measured_qpos: np.ndarray
    measured_qvel: np.ndarray
    stale: np.ndarray
    valid: np.ndarray
    feedback_qpos: np.ndarray
    feedback_qvel: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    delta_qvel: np.ndarray
    qvel: np.ndarray


def step(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         time, delay, history, *, max_age=np.inf, active=None, reset_ids=(),
         force_min=-np.inf, force_max=np.inf, enabled=True):
    """Record before reading; pass the returned History to the next call.

    Start with zeros: ring (nenv, capacity, 1 + 2*nv) in inertia precision,
    integer cursor and length (nenv,). Each frame stores time, qpos, qvel.
    Reset clears selected rows before active rows sample. Time (seconds) and
    timestep are scalar or (nenv,); delay and max_age broadcast to (nenv, nv).
    Use the newest sample whose actual age is at least delay. Missing samples
    have index -1 and zero fields; stale samples retain their slot and values.
    Neither contributes feedback or force. Actual velocity starts from qvel,
    not the prediction, including for inactive samplers and disabled drives.
    """
    inertia = np.asarray(inertia)
    if inertia.ndim != 3 or inertia.shape[1] != inertia.shape[2]:
        raise ValueError('Expected a square inertia batch')
    nenv, nv, _ = inertia.shape
    shape = (nenv, nv)
    dtype = inertia.dtype
    time = np.broadcast_to(np.asarray(time, dtype), (nenv,))
    timestep = np.broadcast_to(np.asarray(timestep, dtype), (nenv,))
    qpos, qvel, delay, max_age = (np.broadcast_to(np.asarray(value, dtype), shape)
                                  for value in (qpos, qvel, delay, max_age))
    if not np.all(np.isfinite(time)) or not np.all(np.isfinite(delay) & (delay >= 0)) or not np.all(max_age >= 0):
        raise ValueError('Expected finite time, finite nonnegative delay and nonnegative max_age')

    frame = np.concatenate((time[:, None], qpos, qvel), axis=1)
    samples = observation_history(frame, *history, np.arange(history.ring.shape[1]),
                                  active=active, reset_ids=reset_ids)
    previous = history.ring[np.arange(nenv), history.cursor.astype(np.intp) - 1, 0]
    continuing = history.length > 0
    continuing[list(reset_ids)] = False
    writing = True if active is None else np.asarray(active)
    if np.any(continuing & ((time < previous) | (writing & (time == previous)))):
        raise ValueError('Expected strictly increasing measurement times between resets')
    stamps = samples.view[:, :, 0]
    ages = time[:, None] - stamps
    eligible = samples.valid[:, :, None] & (ages[:, :, None] >= delay[:, None, :])
    found = eligible.any(axis=1)
    newest = eligible.argmax(axis=1)
    rows, axes = np.ogrid[:nenv, :nv]
    index = np.where(found, samples.indices[rows, newest], -1)
    stamp = np.where(found, stamps[rows, newest], 0)
    position = np.where(found, samples.view[rows, newest, 1 + axes], 0)
    velocity = np.where(found, samples.view[rows, newest, 1 + nv + axes], 0)
    age = ages[rows, newest]
    stale = found & (age > max_age)
    valid = found & ~stale
    feedback_qvel = np.where(valid, velocity, 0)
    feedback_qpos = np.where(valid, position + age * feedback_qvel, 0)
    unlimited, force, qacc = implicit_pd_coupled.step(
        inertia, feedback_qpos, feedback_qvel, target_qpos, target_qvel, kp, kd,
        qfrc_applied, timestep, force_min, force_max, valid & np.asarray(enabled, bool))
    delta = timestep[:, None] * qacc
    return Result(History(samples.ring, samples.cursor, samples.length), index, stamp, position, velocity,
                  stale, valid, feedback_qpos, feedback_qvel, unlimited, force, delta, qvel + delta)
