"""Duration-weighted channel statistics over timestamped observation rings."""

from typing import NamedTuple

import numpy as np


class WindowQuantiles(NamedTuple):
    quantiles: np.ndarray
    median: np.ndarray
    mad: np.ndarray
    coverage: np.ndarray
    valid: np.ndarray
    outlier: np.ndarray


def _quantiles(values, weights, levels):
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    indices = np.searchsorted(cumulative, levels * cumulative[-1], side="left")
    indices[levels == 1] = order.size - 1
    return values[order[indices]]


def view_window_quantiles(
    ring, cursor, length, timestamps, episode, current_episode, now, window, levels, *, present=None, threshold=3
) -> WindowQuantiles:
    """Read the ring (E,H,C) without modifying it. Times and episode IDs are (E,H).

    Only live slots of current_episode (E,) with finite times <= now (E,)
    participate. Sort by time; newest write wins duplicate timestamps. Each
    frame holds until the next timestamp or now, clipped to [now-window, now)
    for nonnegative window (E,). False present (E,H) or (E,H,C) and nonfinite
    readings leave gaps, never extending the preceding sample through them.

    quantiles (E,Q,C) preserve shared levels (Q,) in [0,1]. In ascending value
    order (earlier time first on ties), take the first cumulative duration
    reaching the requested fraction; endpoints select covered extrema.
    Other fields are (E,C). MAD is the weighted median distance to the weighted
    median. Test the latest frame (even at now) only if present and finite:
    distance > threshold * MAD, so any difference counts at zero MAD.
    Zero coverage gives all zeros and false flags.
    """
    if ring.ndim != 3 or not ring.shape[1] or ring.dtype not in (np.float32, np.float64):
        raise ValueError("expected a floating ring of positive capacity")
    nenv, capacity, width = ring.shape
    for vector, limit in ((cursor, capacity - 1), (length, capacity)):
        if vector.shape != (nenv,) or vector.dtype.kind not in "iu" or np.any((vector < 0) | (vector > limit)):
            raise ValueError("invalid ring cursor or length")
    for ids, shape in ((episode, ring.shape[:2]), (current_episode, (nenv,))):
        if ids.shape != shape or ids.dtype.kind not in "iu":
            raise ValueError("expected integer slot and environment episode IDs")
    if timestamps.shape != ring.shape[:2] or timestamps.dtype != ring.dtype:
        raise ValueError("expected timestamps matching ring slots and precision")
    for times in (now, window):
        if times.shape != (nenv,) or times.dtype != ring.dtype or not np.isfinite(times).all():
            raise ValueError("expected finite now and window vectors matching ring precision")
    levels = np.asarray(levels, dtype=ring.dtype)
    threshold = np.asarray(threshold, dtype=ring.dtype)
    if levels.ndim != 1 or not np.all((levels >= 0) & (levels <= 1)):
        raise ValueError("expected a vector of quantile levels in [0,1]")
    if threshold.ndim or not np.isfinite(threshold) or threshold < 0 or np.any(window < 0):
        raise ValueError("expected nonnegative windows and a finite nonnegative threshold")
    usable = np.isfinite(ring)
    if present is not None:
        if present.dtype != np.bool_ or present.shape not in (ring.shape[:2], ring.shape):
            raise ValueError("expected boolean presence per frame or reading")
        usable &= present[..., None] if present.ndim == 2 else present

    quantiles = np.zeros((nenv, levels.size, width), dtype=ring.dtype)
    median = np.zeros((nenv, width), dtype=ring.dtype)
    mad = np.zeros_like(median)
    coverage = np.zeros_like(median)
    outlier = np.zeros_like(median, dtype=bool)
    requests = np.append(levels, ring.dtype.type(0.5))
    for row in range(nenv):
        count = int(length[row])
        slots = (int(cursor[row]) - count + np.arange(count)) % capacity
        times = timestamps[row, slots]
        live = (episode[row, slots] == current_episode[row]) & np.isfinite(times) & (times <= now[row])
        slots = slots[live]
        if not slots.size:
            continue
        slots = slots[np.argsort(times[live], kind="stable")]
        starts = np.maximum(timestamps[row, slots], now[row] - window[row])
        durations = np.diff(starts, append=now[row])
        latest = slots[-1]
        for channel in range(width):
            covered = (durations > 0) & usable[row, slots, channel]
            if not covered.any():
                continue
            weights = durations[covered]
            values = ring[row, slots[covered], channel]
            coverage[row, channel] = weights.sum()
            selected = _quantiles(values, weights, requests)
            quantiles[row, :, channel] = selected[:-1]
            center = median[row, channel] = selected[-1]
            spread = mad[row, channel] = _quantiles(np.abs(values - center), weights, requests[-1:])[0]
            if usable[row, latest, channel]:
                outlier[row, channel] = abs(ring[row, latest, channel] - center) > threshold * spread
    return WindowQuantiles(quantiles, median, mad, coverage, coverage > 0, outlier)
