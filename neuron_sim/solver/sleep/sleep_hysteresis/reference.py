"""Duration-weighted sleep hysteresis for batched rigid-body islands."""

from typing import NamedTuple

import numpy as np

from neuron_sim.runtime.flags import bit


class HysteresisState(NamedTuple):
    body_island: np.ndarray
    samples: np.ndarray
    durations: np.ndarray
    head: np.ndarray
    count: np.ndarray
    elapsed: np.ndarray
    asleep: np.ndarray


class HysteresisResult(NamedTuple):
    state: HysteresisState
    mean: np.ndarray
    wake: np.ndarray
    flags: np.ndarray


def init_state(nenv, nbody, capacity, dtype=np.float64) -> HysteresisState:
    """Allocate empty rings; head is the next slot to overwrite."""
    if capacity < 1 or np.dtype(dtype) not in (np.float32, np.float64):
        raise ValueError('expected positive capacity and float32 or float64')
    shape = (nenv, nbody)
    samples = np.zeros((*shape, capacity), dtype)
    head = np.zeros(shape, np.int32)
    return HysteresisState(np.full(shape, -1, np.int32), samples, np.zeros_like(samples), head,
                           np.zeros_like(head), np.zeros(shape, dtype), np.zeros(shape, bool))


def _members(labels):
    same = labels[:, :, None] == labels[:, None, :]
    return (same & (labels[:, :, None] >= 0)) | np.eye(labels.shape[1], dtype=bool)


def run(state: HysteresisState, body_island, activity, dt, enter_threshold, exit_threshold,
        enter_duration, exit_duration, wake, *, reset=None, flags=None) -> HysteresisResult:
    """Advance dynamic bodies (nenv, nbody) without modifying inputs.

    Each persistent body carries a copy of its island's ring. Nonnegative
    labels group bodies; -1 denotes independent singletons. A split inherits
    its parent. Multiple parents discard history but retain a unanimous sleep
    bit and start sampling anew. Mixed sleep, explicit wake or environment
    reset clears the island and suppresses sampling for this frame.

    Store the island maximum and dt for the last capacity frames. The weighted
    mean must stay <= enter_threshold or >= exit_threshold for the respective
    duration. A transition resets only the consecutive timer. Thresholds,
    durations and dt are scalars or per environment. Bad parameters reset an
    environment; bad activity or labels reset the island. Both set BAD_STATE.
    """
    shape = activity.shape
    dtype = activity.dtype
    if activity.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 body activity')
    nenv = shape[0]
    if reset is None:
        reset = np.zeros(nenv, bool)
    if flags is None:
        flags = np.zeros(nenv, np.int32)
    if reset.shape != (nenv,) or reset.dtype != np.bool_ or flags.shape != (nenv,) or flags.dtype.kind not in 'iu':
        raise ValueError('expected per-environment reset mask and integer flags')
    if any(field.shape != shape for field in (body_island, state.body_island, state.head, state.count,
                                              state.elapsed, state.asleep, wake)):
        raise ValueError('inconsistent body shapes')
    if any(field.dtype.kind != 'i' for field in (body_island, state.body_island, state.head, state.count)) or any(
        field.dtype != np.bool_ for field in (wake, state.asleep)
    ):
        raise ValueError('expected signed labels and indices, boolean masks')
    if (state.samples.ndim != 3 or state.samples.shape[:2] != shape or not state.samples.shape[2]
            or state.durations.shape != state.samples.shape
            or any(field.dtype != dtype for field in (state.samples, state.durations, state.elapsed))):
        raise ValueError('inconsistent window shape or precision')
    capacity = state.samples.shape[2]
    step, low, high, entry, departure = params = tuple(
        np.broadcast_to(np.asarray(value, dtype=dtype), (nenv,))[:, None]
        for value in (dt, enter_threshold, exit_threshold, enter_duration, exit_duration)
    )
    bad_env = (step <= 0) | (low >= high)
    for value in params:
        bad_env |= ~np.isfinite(value) | (value < 0)
    members = _members(body_island)

    def any_member(mask):
        return (members & mask[:, None, :]).any(axis=2)

    merged = (members & ~_members(state.body_island)).any(axis=2)
    sleeping = any_member(state.asleep)
    mixed = sleeping & any_member(~state.asleep)
    bad = (body_island < -1) | ~np.isfinite(activity) | (activity < 0)
    fault = bad_env[:, 0] | bad.any(axis=1)
    stopped = reset[:, None] | bad_env | mixed | any_member(wake | bad)
    clear = stopped | merged
    samples = np.where(clear[..., None], 0, state.samples)
    durations = np.where(clear[..., None], 0, state.durations)
    head = np.where(clear, 0, state.head)
    count = np.where(clear, 0, state.count)
    peak = np.max(np.where(members, activity[:, None, :], 0), axis=2, initial=0)
    env, body = np.nonzero(~stopped)
    slot = env, body, head[env, body]
    samples[slot] = peak[env, body]
    durations[slot] = step[env, 0]
    head = (head + ~stopped) % capacity
    count = np.minimum(count + ~stopped, capacity)

    order = (head[..., None] + np.arange(capacity)) % capacity

    def total(values):
        return np.take_along_axis(values, order, axis=2).cumsum(axis=2)[..., -1]

    weight = total(durations)
    mean = np.divide(total(samples * durations), weight, out=np.zeros(shape, dtype), where=weight > 0)
    qualifying = ~stopped & np.where(sleeping, mean >= high, mean <= low)
    elapsed = np.where(qualifying, np.where(clear, 0, state.elapsed) + step, 0)
    switch = qualifying & (elapsed >= np.where(sleeping, departure, entry))
    asleep = ~stopped & (sleeping ^ switch)
    updated = HysteresisState(body_island.copy(), samples, durations, head, count,
                              np.where(switch, 0, elapsed), asleep)
    return HysteresisResult(updated, mean, stopped | (sleeping & switch),
                            flags | (fault.astype(flags.dtype) << bit('BAD_STATE')))
