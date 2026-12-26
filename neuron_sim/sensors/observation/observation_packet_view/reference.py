"""Latest complete observations from a finite packet table."""

from typing import NamedTuple

import numpy as np


class PacketView(NamedTuple):
    observation: np.ndarray
    generation: np.ndarray
    sequence: np.ndarray
    sample_time: np.ndarray
    pending: np.ndarray
    seen: np.ndarray
    age: np.ndarray
    timed_out: np.ndarray
    accepted: np.ndarray
    duplicate: np.ndarray
    wrong_generation: np.ndarray
    incomplete: np.ndarray
    stale: np.ndarray
    pending_count: np.ndarray


def _ticks(name, values, shape):
    values = np.asarray(values)
    if values.dtype.kind not in 'iu' or np.any(values < 0) or np.any(values > np.iinfo(np.int64).max):
        raise ValueError(f'{name} must contain nonnegative int64-compatible integers')
    return np.broadcast_to(values.astype(np.int64, copy=False), shape)


def observation_packet_view(
    values, present, generation, sequence, sample_time, arrival, now, timeout, state=None, *, reset_ids=()
) -> PacketView:
    """Advance a fixed (environment, group, packet, channel) table by one frame.

    Keep the table unchanged and pass back the previous result. Boolean present
    matches values; packet metadata broadcasts to (E,G,P). Integer now is scalar
    or (E,), nondecreasing; timeout broadcasts to (E,G). Reset increments the
    selected generations (initially zero) before delivery, not the transport clock.

    Count newly due packets by group: wrong generation first, then missing or
    nonfinite channels, then duplicates (earliest complete arrival wins, ties
    by slot). Commit only the greatest sequence above the held sequence; other
    distinct candidates are stale. Sequence orders samples within a generation.
    Age is measured from sampling; age >= timeout flags but does not erase data.
    Empty groups have zero values and age, sequence/time -1 and timed_out true.
    """
    if values.ndim != 4 or not values.shape[-1] or values.dtype not in (np.float32, np.float64):
        raise ValueError('values must be a grouped float32 or float64 packet table with channels')
    if present.shape != values.shape or present.dtype != np.bool_:
        raise ValueError('present must be a boolean mask matching values')
    slots = values.shape[:3]
    shape = slots[:2]
    batch = shape[:1]
    frame = (*shape, values.shape[-1])
    generation = _ticks('generation', generation, slots)
    sequence = _ticks('sequence', sequence, slots)
    sample_time = _ticks('sample_time', sample_time, slots)
    arrival = _ticks('arrival', arrival, slots)
    now = _ticks('now', now, batch)[:, None]
    timeout = _ticks('timeout', timeout, shape)
    if np.any(sample_time > arrival):
        raise ValueError('sample_time cannot follow arrival')
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('reset_ids must be a one-dimensional integer sequence')
    if np.any(ids < 0) or np.any(ids >= batch[0]):
        raise IndexError('reset_ids outside batch')
    ids = ids.astype(np.intp, copy=False)

    if state is None:
        held = np.zeros(frame, values.dtype)
        episode = np.zeros(batch, np.int64)
        last = np.full(shape, -1, np.int64)
        stamp = np.full(shape, -1, np.int64)
        pending = np.ones(slots, bool)
        seen = np.zeros(slots, bool)
    else:
        for field, size, dtype in (
            (state.observation, frame, values.dtype), (state.generation, batch, np.int64),
            (state.sequence, shape, np.int64), (state.sample_time, shape, np.int64),
            (state.pending, slots, np.bool_), (state.seen, slots, np.bool_),
        ):
            if field.shape != size or field.dtype != dtype:
                raise ValueError('state does not match packet table')
        held, episode, last, stamp, pending, seen = (field.copy() for field in state[:6])
    episode[ids] += 1
    seen[ids] = False
    held[ids] = 0
    last[ids] = stamp[ids] = -1

    due = pending & (arrival <= now[..., None])
    pending[due] = False
    current = generation == episode[:, None, None]
    complete = (present & np.isfinite(values)).all(axis=-1)
    eligible = due & current & complete
    seen |= eligible
    keys = np.where(seen, sequence, -1)
    order = np.lexsort((arrival, keys))
    sorted_keys = np.take_along_axis(keys, order, axis=-1)
    repeated = np.zeros(slots, bool)
    np.put_along_axis(repeated, order[..., 1:], sorted_keys[..., 1:] == sorted_keys[..., :-1], axis=-1)
    candidates = eligible & ~repeated
    best = np.where(candidates, sequence, -1).max(axis=-1, initial=-1)
    accepted = best > last
    winner = candidates & (sequence == best[..., None]) & accepted[..., None]
    held[accepted] = values[winner]
    last[accepted] = best[accepted]
    stamp[accepted] = sample_time[winner]
    age = now - np.where(last >= 0, stamp, now)
    return PacketView(
        held, episode, last, stamp, pending, seen, age, (last < 0) | (age >= timeout),
        accepted.astype(np.int64), (eligible & repeated).sum(axis=-1),
        (due & ~current).sum(axis=-1), (due & current & ~complete).sum(axis=-1),
        candidates.sum(axis=-1) - accepted, pending.sum(axis=-1),
    )
