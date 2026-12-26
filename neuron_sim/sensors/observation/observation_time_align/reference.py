"""Read asynchronous sensor channels from an observation history without advancing it."""

from typing import NamedTuple

import numpy as np


class TimeAlignResult(NamedTuple):
    observation: np.ndarray
    left: np.ndarray
    right: np.ndarray
    age: np.ndarray
    missing: np.ndarray
    valid: np.ndarray


def _slerp(start, end, fraction):
    dot = np.sum(start * end, axis=-1, keepdims=True)
    end = np.where(dot < 0, -end, end)
    angle = np.arccos(np.minimum(np.abs(dot), 1))
    left = np.where(angle == 0, 1 - fraction, np.sin((1 - fraction) * angle))
    right = np.where(angle == 0, fraction, np.sin(fraction * angle))
    result = left * start + right * end
    return result / np.linalg.norm(result, axis=-1, keepdims=True)


def observation_time_align(
    ring, cursor, length, timestamps, episode, current_episode, query, kinds, *, present=None, max_age=np.inf
) -> TimeAlignResult:
    """Align (E,Q) finite queries to the observation history's (E,H,W) ring, next cursor and length.

    Each of C kinds consumes one column ('continuous', 'discrete') or four
    ('rotation', unit wxyz). Times are (E,H) or (E,H,C); all floats share
    precision. Only live slots with (E,H) episode matching (E,) current_episode
    participate. Optional boolean (E,H,C) present marks actual samples. Skip
    nonfinite samples and zero quaternions. Newest write wins time ties.

    Return (E,Q,W) readings and (E,Q,C) metadata. Left/right are inclusive
    physical slots (-1 absent); age is query minus left time (+inf if absent).
    Linear and shortest-arc interpolation need both sides; discrete holds left.
    Missing readings are zero. Stale readings remain available but invalid
    when age exceeds scalar or per-channel max_age. Inputs are read-only.
    """
    if ring.ndim != 3 or not ring.shape[1] or ring.dtype not in (np.float32, np.float64):
        raise ValueError("expected a floating ring of positive capacity")
    nenv, capacity, width = ring.shape
    channels = len(kinds)
    if any(kind not in ('continuous', 'rotation', 'discrete') for kind in kinds):
        raise ValueError("unknown channel kind")
    if width != sum(4 if kind == 'rotation' else 1 for kind in kinds):
        raise ValueError("channel layout does not match ring width")
    for vector, limit in ((cursor, capacity - 1), (length, capacity)):
        if vector.shape != (nenv,) or vector.dtype.kind not in 'iu' or np.any((vector < 0) | (vector > limit)):
            raise ValueError("invalid ring cursor or length")
    if episode.shape != (nenv, capacity) or current_episode.shape != (nenv,):
        raise ValueError("expected slot and environment episode IDs")
    if episode.dtype.kind not in 'iu' or current_episode.dtype.kind not in 'iu':
        raise ValueError("episode IDs must be integers")
    if query.ndim != 2 or query.shape[0] != nenv or not np.isfinite(query).all():
        raise ValueError("expected finite queries per environment")
    if query.dtype != ring.dtype or timestamps.dtype != ring.dtype:
        raise ValueError("mixed floating precision")
    shape = (nenv, capacity, channels)
    if timestamps.shape == shape[:2]:
        timestamps = np.broadcast_to(timestamps[..., None], shape)
    if timestamps.shape != shape:
        raise ValueError("expected timestamps per slot or per channel")
    if present is not None and (present.shape != shape or present.dtype != np.bool_):
        raise ValueError("expected boolean presence per channel")
    limit = np.asarray(max_age, dtype=ring.dtype)
    if limit.shape not in ((), (channels,)) or not np.all(limit >= 0):
        raise ValueError("expected nonnegative scalar or per-channel max_age")

    rows = np.arange(nenv)[:, None]
    offsets = np.arange(capacity)
    slots = (cursor.astype(np.intp)[:, None] - 1 - offsets) % capacity
    live = (offsets < length[:, None]) & (episode[rows, slots] == current_episode[:, None])
    observation = np.zeros((*query.shape, width), dtype=ring.dtype)
    left = np.full((*query.shape, channels), -1, dtype=np.intp)
    right = np.full_like(left, -1)
    age = np.full(left.shape, np.inf, dtype=ring.dtype)
    missing = np.ones(left.shape, dtype=bool)
    column = 0
    for channel, kind in enumerate(kinds):
        block = slice(column, column + (4 if kind == 'rotation' else 1))
        column = block.stop
        values = ring[rows, slots, block]
        times = timestamps[rows, slots, channel]
        usable = live & np.isfinite(times) & np.isfinite(values).all(axis=-1)
        if present is not None:
            usable &= present[rows, slots, channel]
        if kind == 'rotation':
            usable &= np.any(values != 0, axis=-1)

        before = usable[:, None] & (times[:, None] <= query[..., None])
        after = usable[:, None] & (times[:, None] >= query[..., None])
        low = np.argmax(np.where(before, times[:, None], -np.inf), axis=-1)
        high = np.argmin(np.where(after, times[:, None], np.inf), axis=-1)
        has_left, has_right = before.any(axis=-1), after.any(axis=-1)
        left[..., channel] = np.where(has_left, slots[rows, low], -1)
        right[..., channel] = np.where(has_right, slots[rows, high], -1)
        np.subtract(query, times[rows, low], out=age[..., channel], where=has_left)
        found = has_left if kind == 'discrete' else has_left & has_right
        missing[..., channel] = ~found
        output = observation[..., block]
        output[found] = values[rows, low][found]
        if kind == 'discrete':
            continue
        env, index = np.nonzero(found & (low != high))
        first, last = low[env, index], high[env, index]
        span = times[env, last] - times[env, first]
        fraction = (age[env, index, channel] / span)[:, None]
        start, end = values[env, first], values[env, last]
        if kind == 'rotation':
            output[env, index] = _slerp(start, end, fraction)
        else:
            output[env, index] = (1 - fraction) * start + fraction * end

    return TimeAlignResult(observation, left, right, age, missing, ~missing & (age <= limit))
