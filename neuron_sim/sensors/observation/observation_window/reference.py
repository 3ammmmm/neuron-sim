"""Time integrals over batched observation histories."""

from typing import NamedTuple

import numpy as np


class ObservationWindowResult(NamedTuple):
    integral: np.ndarray
    square_integral: np.ndarray
    mean: np.ndarray
    rms: np.ndarray
    duration: np.ndarray
    valid: np.ndarray


def observation_window(
    ring, cursor, length, timestamps, start, end, *, present=None, reset_ids=()
) -> ObservationWindowResult:
    """Integrate one (E,) window per row of a read-only (E,H,C) ring.

    cursor is the next write slot, length the number of live slots. Use
    increasing (E,H) timestamps in write order and matching float precision.
    Only consecutive finite samples with positive time span contribute;
    boolean present (E,H) or (E,H,C) can mark additional gaps. Reset rows
    are empty for this query; persist resets via the history writer.

    All results are (E,C). Normalize by covered time only. No overlap,
    including empty or reversed windows, gives zeros and valid=False.
    """
    if ring.ndim != 3 or not ring.shape[1] or ring.dtype not in (np.float32, np.float64):
        raise ValueError("expected a float32 or float64 ring with positive capacity")
    nenv, capacity, channels = ring.shape
    for vector, limit in ((cursor, capacity - 1), (length, capacity)):
        if vector.shape != (nenv,) or vector.dtype.kind not in 'iu' or np.any((vector < 0) | (vector > limit)):
            raise ValueError("invalid ring cursor or length")
    if timestamps.shape != (nenv, capacity) or timestamps.dtype != ring.dtype:
        raise ValueError("expected one timestamp per slot in ring precision")
    for bound in (start, end):
        if bound.shape != (nenv,) or bound.dtype != ring.dtype or not np.isfinite(bound).all():
            raise ValueError("expected finite window bounds per environment in ring precision")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError("reset_ids must be an integer sequence")
    if np.any((ids < 0) | (ids >= nenv)):
        raise IndexError("reset_ids outside batch")

    rows = np.arange(nenv)[:, None]
    ages = np.arange(capacity - 1, -1, -1)
    slots = (cursor.astype(np.intp)[:, None] - 1 - ages) % capacity
    times = timestamps[rows, slots]
    values = ring[rows, slots]
    live = (ages < length[:, None]) & np.isfinite(times)
    live[ids.astype(np.intp)] = False
    usable = live[..., None] & np.isfinite(values)
    if present is not None:
        if present.shape not in (timestamps.shape, ring.shape) or present.dtype != np.bool_:
            raise ValueError("expected boolean presence per slot or channel")
        usable &= (present[..., None] if present.ndim == 2 else present)[rows, slots]

    left = np.maximum(times[:, :-1], start[:, None])
    right = np.minimum(times[:, 1:], end[:, None])
    covered = usable[:, :-1] & usable[:, 1:] & (right > left)[..., None]
    env, edge, channel = np.nonzero(covered)
    first, last = times[env, edge], times[env, edge + 1]
    low, high = left[env, edge], right[env, edge]
    before, after = values[env, edge, channel], values[env, edge + 1, channel]

    def interpolate(time):
        fraction = (time - first) / (last - first)
        return (1 - fraction) * before + fraction * after

    def integrate(average):
        total = np.zeros((nenv, channels), dtype=ring.dtype)
        np.add.at(total, (env, channel), (high - low) * average)
        return total

    initial, final = interpolate(low), interpolate(high)
    duration = integrate(1)
    integral = integrate((initial + final) / 2)
    square_integral = integrate((initial * initial + initial * final + final * final) / 3)
    valid = duration > 0
    divisor = np.where(valid, duration, 1)
    return ObservationWindowResult(
        integral, square_integral, integral / divisor, np.sqrt(square_integral / divisor), duration, valid
    )
