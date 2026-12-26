"""Fixed-capacity observation histories for independently advancing environments."""

from typing import NamedTuple

import numpy as np


class HistoryResult(NamedTuple):
    ring: np.ndarray
    cursor: np.ndarray
    length: np.ndarray
    indices: np.ndarray
    view: np.ndarray
    valid: np.ndarray


def observation_history(obs, ring, cursor, length, ages, *, active=None, reset_ids=(), fill_value=0) -> HistoryResult:
    """Write one (nenv, width) frame and gather shared nonnegative ages in request order.

    Start with a zero (nenv, capacity, width) ring and zero (nenv,) next-write
    cursors and lengths. Reset selected rows to this state before writing.
    Only active rows append; paused rows still read their latest history.
    Pass the returned state to the next call. Inputs are not modified.

    Age zero is the latest stored frame. Indices and validity are (nenv, nages);
    missing or evicted frames have index -1 and fill_value in the width-wide view.
    """
    if obs.ndim != 2 or obs.dtype not in (np.float32, np.float64):
        raise ValueError("obs must be a float32 or float64 frame")
    if ring.ndim != 3 or ring.shape[::2] != obs.shape or ring.dtype != obs.dtype:
        raise ValueError("ring must match obs batch, width and precision")
    nenv, capacity, _ = ring.shape
    if not capacity:
        raise ValueError("ring must have positive capacity")
    for name, values, limit in (("cursor", cursor, capacity - 1), ("length", length, capacity)):
        if values.shape != (nenv,) or values.dtype.kind not in "iu":
            raise ValueError(f"{name} must be an integer vector per batch")
        if np.any(values < 0) or np.any(values > limit):
            raise ValueError(f"{name} outside ring bounds")
    ages = np.asarray(ages)
    ids = np.asarray(reset_ids)
    for name, values in (("ages", ages), ("reset_ids", ids)):
        if values.ndim != 1 or (values.size and values.dtype.kind not in "iu"):
            raise ValueError(f"{name} must be a one-dimensional integer sequence")
    if np.any(ages < 0):
        raise ValueError("ages must be nonnegative")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("reset_ids outside batch")
    ids = ids.astype(np.intp, copy=False)
    active = np.ones(nenv, dtype=bool) if active is None else np.asarray(active)
    if active.shape != (nenv,) or active.dtype != np.bool_:
        raise ValueError("active must be a boolean vector per batch")

    history = ring.copy()
    write = cursor.astype(np.intp)
    count = length.astype(np.intp)
    history[ids] = 0
    write[ids] = 0
    count[ids] = 0
    history[active, write[active]] = obs[active]
    write[active] = (write[active] + 1) % capacity
    count[active] = np.minimum(count[active] + 1, capacity)

    valid = ages < count[:, None]
    rows, columns = np.nonzero(valid)
    indices = np.full(valid.shape, -1, dtype=np.intp)
    slots = (write[rows] - 1 - ages[columns].astype(np.intp)) % capacity
    indices[rows, columns] = slots
    view = np.full((*valid.shape, obs.shape[1]), fill_value, dtype=obs.dtype)
    view[rows, columns] = history[rows, slots]
    return HistoryResult(history, write, count, indices, view, valid)
