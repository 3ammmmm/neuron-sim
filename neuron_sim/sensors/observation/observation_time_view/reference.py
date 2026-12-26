"""Read asynchronous scalar channels from fixed-capacity observation rings."""

from typing import NamedTuple

import numpy as np


class ObservationTimeView(NamedTuple):
    view: np.ndarray
    left_id: np.ndarray
    right_id: np.ndarray
    left_index: np.ndarray
    right_index: np.ndarray
    age: np.ndarray
    valid: np.ndarray
    stale: np.ndarray


def observation_time_view(
    ring,
    time,
    sample_id,
    episode_id,
    valid,
    cursor,
    current_episode,
    query_time,
    *,
    linear,
    max_age=np.inf,
    fill_value=0,
) -> ObservationTimeView:
    """Query one time per environment without modifying the history.

    Values, timestamps, sample IDs, episode IDs and live bits are (E,K,C).
    The next-write cursor is (E,C). Only live finite samples matching the
    current episode (E,) participate; change that ID on reset. Equal times
    favor the most recent write, independently of the numeric sample ID.

    query_time is (E,); linear is a boolean (C,) mask. True requires both
    neighbors, False holds the left value. Exact hits use one slot twice.
    All outputs are (E,C). Both neighbors are reported even for invalid or
    held results, with -1 for absent IDs and slots. Age is query minus left
    time (+inf without a left sample). Only age strictly above the scalar
    or per-channel max_age marks an existing left sample stale. Stale and
    otherwise unavailable results return fill_value and valid=False.
    """
    if ring.ndim != 3 or ring.dtype not in (np.float32, np.float64) or not ring.shape[1]:
        raise ValueError("ring must be float32 or float64 with positive capacity")
    nenv, capacity, channels = ring.shape
    if time.shape != ring.shape or time.dtype != ring.dtype:
        raise ValueError("time must match ring shape and precision")
    if query_time.shape != (nenv,) or query_time.dtype != ring.dtype or not np.isfinite(query_time).all():
        raise ValueError("query_time must be a finite vector matching ring precision")
    for array, shape in ((sample_id, ring.shape), (episode_id, ring.shape), (current_episode, (nenv,))):
        if array.shape != shape or array.dtype.kind != "i":
            raise ValueError("sample and episode IDs must be signed integers of the expected shape")
    if cursor.shape != (nenv, channels) or cursor.dtype.kind not in "iu" or np.any((cursor < 0) | (cursor >= capacity)):
        raise ValueError("cursor must contain one in-range next slot per environment and channel")
    if valid.shape != ring.shape or valid.dtype != np.bool_ or np.any(valid & (sample_id < 0)):
        raise ValueError("valid must be boolean with nonnegative live sample IDs")
    linear = np.asarray(linear)
    if linear.shape != (channels,) or linear.dtype != np.bool_:
        raise ValueError("linear must be a boolean channel mask")
    limit = np.asarray(max_age, dtype=ring.dtype)
    if limit.shape not in ((), (channels,)) or not np.all(limit >= 0):
        raise ValueError("max_age must be nonnegative and scalar or per channel")

    rows = np.arange(nenv)[:, None]
    cols = np.arange(channels)
    live = valid & (episode_id == current_episode[:, None, None]) & np.isfinite(time) & np.isfinite(ring)
    query = query_time[:, None]
    left = np.max(np.where(live & (time <= query[:, None]), time, -np.inf), axis=1)
    right = np.min(np.where(live & (time >= query[:, None]), time, np.inf), axis=1)
    distance = (cursor.astype(np.intp)[:, None] - 1 - np.arange(capacity)[None, :, None]) % capacity

    def neighbor(stamp):
        matches = live & (time == stamp[:, None])
        index = np.argmin(np.where(matches, distance, capacity), axis=1)
        present = np.isfinite(stamp)
        ids = np.where(present, sample_id[rows, index, cols], -1)
        return np.where(present, index, -1), ids, ring[rows, index, cols]

    left_index, left_id, before = neighbor(left)
    right_index, right_id, after = neighbor(right)
    age = query - left
    stale = (left_index >= 0) & (age > limit)
    usable = (left_index >= 0) & ~stale & (~linear | (right_index >= 0))
    blend = usable & linear & (left != right)
    view = np.where(usable, before, ring.dtype.type(fill_value))
    weight = age[blend] / (right[blend] - left[blend])
    view[blend] = (1 - weight) * before[blend] + weight * after[blend]
    return ObservationTimeView(view, left_id, right_id, left_index, right_index, age, usable, stale)
