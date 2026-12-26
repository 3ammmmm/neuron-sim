"""Pairwise-complete lag correlations for batched observation histories."""

from typing import NamedTuple

import numpy as np


class LagResult(NamedTuple):
    lags: np.ndarray
    overlap: np.ndarray
    correlation: np.ndarray
    valid: np.ndarray
    best_lag: np.ndarray
    best_correlation: np.ndarray
    best_valid: np.ndarray


def _available(values, mask):
    finite = np.isfinite(values)
    if mask is None:
        return finite
    if mask.shape != values.shape or mask.dtype != np.bool_:
        raise ValueError("validity masks must be boolean and match the histories")
    return finite & mask


def _center(values, paired, divisor):
    samples = np.where(paired, values, 0)
    exponent = np.frexp(np.abs(samples).max(axis=1, keepdims=True))[1]
    scaled = np.ldexp(samples, -exponent)
    anchor = scaled[np.arange(len(values)), paired.argmax(axis=1)]
    delta = np.where(paired, scaled - anchor[:, None], 0)
    mean = delta.sum(axis=1) / divisor
    return np.where(paired, delta - mean[:, None], 0)


def run(first, second, min_lag, max_lag, *, first_valid=None, second_valid=None, episode=None, min_overlap=2):
    """Compare first[t] with second[t + lag] for each integer lag in the closed range.

    Histories are same-precision (environment, time) arrays, oldest first.
    Optional boolean masks and integer episode labels have the same shape.
    Only the final contiguous episode participates, even if labels recur.
    Missing or nonfinite samples exclude pairs without compressing time.

    Columns follow lags in ascending order. Too few pairs or either constant
    channel gives zero correlation and false validity, retaining the count.
    Maximize signed Pearson correlation; exact ties prefer smaller absolute
    lag then smaller signed lag. Rows without a valid peak return zeros and false.
    """
    if first.ndim != 2 or second.shape != first.shape:
        raise ValueError("expected matching (environment, time) histories")
    if first.dtype not in (np.float32, np.float64) or second.dtype != first.dtype:
        raise ValueError("expected matching float32 or float64 histories")
    for value in (min_lag, max_lag, min_overlap):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError("lag bounds and min_overlap must be integers")
    min_lag, max_lag = int(min_lag), int(max_lag)
    if min_lag > max_lag or min_overlap < 2:
        raise ValueError("expected ordered bounds and min_overlap >= 2")

    left = _available(first, first_valid)
    right = _available(second, second_valid)
    if episode is not None:
        if episode.shape != first.shape or episode.dtype.kind not in "iu":
            raise ValueError("episode must contain integer labels matching the histories")
        current = np.logical_and.accumulate(episode[:, ::-1] == episode[:, -1:], axis=1)[:, ::-1]
        left &= current
        right &= current

    nenv, width = first.shape
    lags = np.arange(min_lag, max_lag + 1, dtype=np.int64)
    overlap = np.zeros((nenv, len(lags)), dtype=np.int64)
    correlation = np.zeros(overlap.shape, dtype=first.dtype)
    valid = np.zeros(overlap.shape, dtype=bool)
    best_lag = np.zeros(nenv, dtype=np.int64)
    best_correlation = np.zeros(nenv, dtype=first.dtype)
    best_valid = np.zeros(nenv, dtype=bool)
    for column, lag in enumerate(range(min_lag, max_lag + 1)):
        if abs(lag) >= width:
            continue
        source = slice(max(0, -lag), min(width, width - lag))
        target = slice(max(0, lag), min(width, width + lag))
        paired = left[:, source] & right[:, target]
        count = overlap[:, column]
        count[:] = paired.sum(axis=1)
        divisor = np.maximum(count, 1).astype(first.dtype)
        centered_first = _center(first[:, source], paired, divisor)
        centered_second = _center(second[:, target], paired, divisor)
        energy_first = (centered_first ** 2).sum(axis=1)
        energy_second = (centered_second ** 2).sum(axis=1)
        norm = np.sqrt(energy_first * energy_second)
        usable = valid[:, column] = (count >= min_overlap) & (norm > 0)
        score = correlation[:, column]
        np.divide((centered_first * centered_second).sum(axis=1), norm, out=score, where=usable)
        np.clip(score, -1, 1, out=score)
        closer = (score == best_correlation) & (abs(lag) < np.abs(best_lag))
        update = usable & (~best_valid | (score > best_correlation) | closer)
        best_lag[update] = lag
        best_correlation[update] = score[update]
        best_valid |= usable
    return LagResult(lags, overlap, correlation, valid, best_lag, best_correlation, best_valid)
