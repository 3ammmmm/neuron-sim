"""Multi-rate sample-and-hold feedback for a frozen transmission."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.transmission_pd import reference as transmission_pd


class Samples(NamedTuple):
    time: np.ndarray
    length: np.ndarray
    velocity: np.ndarray


class State(NamedTuple):
    time: np.ndarray
    next_sample: np.ndarray
    target: Samples
    feedback: Samples


class Result(NamedTuple):
    state: State
    sample_count: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    qvel: np.ndarray


def _ticks(value, shape):
    value = np.asarray(value)
    if value.dtype.kind not in 'iu' or np.any(value < 0) or np.any(value > np.iinfo(np.int64).max):
        raise ValueError('Expected nonnegative integer ticks')
    return np.broadcast_to(value.astype(np.int64, copy=False), shape)


def _hold(samples, cutoff, previous, reset, dtype):
    shape = cutoff.shape
    times = np.asarray(samples.time)
    if times.ndim != 2 or times.shape[0] != shape[0]:
        raise ValueError('Expected per-environment sample times')
    times = _ticks(times, times.shape)
    if np.any(np.diff(times, axis=1) <= 0):
        raise ValueError('Expected increasing sample times')
    length, velocity = (np.asarray(field, dtype=dtype) for field in samples[1:])
    if length.shape != times.shape + shape[1:] or velocity.shape != length.shape:
        raise ValueError('Expected sample values of shape (nenv, nrecord, nu)')
    if previous is None:
        previous = Samples(np.full(shape, -1, np.int64), np.zeros(shape, dtype), np.zeros(shape, dtype))
    held = Samples(*(np.where(reset, empty, field) for empty, field in zip((-1, 0, 0), previous, strict=True)))
    if not times.shape[1]:
        return held
    index = np.maximum(0, (times[:, :, None] <= cutoff[:, None, :]).sum(axis=1) - 1)
    rows, drives = np.ogrid[:shape[0], :shape[1]]
    stamp = times[rows, index]
    update = (stamp <= cutoff) & (stamp > held.time)
    return Samples(np.where(update, stamp, held.time),
                   np.where(update, length[rows, index, drives], held.length),
                   np.where(update, velocity[rows, index, drives], held.velocity))


def step(inertia, actuator_moment, qvel, targets, history, kp, kd, period, phase, delay,
         substep_ticks, tick_seconds, state=None, reset_ids=(), force_min=-np.inf,
         force_max=np.inf, enabled=True, qfrc_applied=0):
    """Advance one physical substep, consuming all samples due at its start.

    Clocks use nonnegative int64 ticks from local reset. Period, initial offset
    phase and measurement delay broadcast to (nenv, nu) and stay fixed between
    resets. Substep ticks are scalar or per environment; tick_seconds is scalar.
    Targets and history are Samples with sorted (nenv, nrecord) timestamps and
    (nenv, nrecord, nu) length/velocity pairs in actuator space. Supply all
    newly eligible records, including delayed history, in the local epoch.

    At event s take the latest target through s and measurement through s-delay.
    These cutoffs are monotone, so only the last due event needs a lookup.
    Held fields are (nenv, nu); time -1 denotes missing data. Until both are
    present the drive exerts no force. Each solve predicts end feedback from
    held length and velocity plus the joint implicit response, not live qvel.
    Reset clears only clock/cache rows; the caller supplies physical qvel.
    """
    inertia = np.asarray(inertia)
    shape = np.shape(actuator_moment)[:2]
    nenv, _ = shape
    period, phase, delay = (_ticks(field, shape) for field in (period, phase, delay))
    ticks = _ticks(substep_ticks, (nenv,))
    seconds = np.asarray(tick_seconds, dtype=inertia.dtype)
    if np.any(phase >= period) or np.any(ticks == 0) or seconds.ndim or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError('Expected phase < period and positive substep duration')
    reset = np.zeros(nenv, bool)
    if np.size(reset_ids):
        ids = np.asarray(reset_ids)
        if ids.ndim != 1 or ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids >= nenv):
            raise ValueError('Invalid reset_ids')
        reset[ids] = True
    now = np.zeros(nenv, np.int64) if state is None else np.where(reset, 0, state.time)
    cursor = phase if state is None else np.where(reset[:, None], phase, state.next_sample)
    count = np.maximum(0, (now[:, None] - cursor) // period + 1)
    next_sample = cursor + count * period
    if np.any(next_sample <= now[:, None]) or np.any(now + ticks < now):
        raise ValueError('Clock overflow')
    event = np.where(count > 0, next_sample - period, -1)
    target = _hold(targets, event, state.target if state else None, reset[:, None], inertia.dtype)
    feedback = _hold(history, event - delay, state.feedback if state else None, reset[:, None], inertia.dtype)
    active = np.asarray(enabled, bool) & (target.time >= 0) & (feedback.time >= 0)
    raw, force, generalized, delta = transmission_pd.step(
        inertia, actuator_moment, feedback.length, feedback.velocity, target.length, target.velocity,
        kp, kd, ticks.astype(inertia.dtype) * seconds, force_min, force_max, active, qfrc_applied)
    committed = State(now + ticks, next_sample, target, feedback)
    return Result(committed, count, raw, force, generalized, np.asarray(qvel, dtype=inertia.dtype) + delta)
