"""Weighted circular statistics for a frame of batched state channels."""

from typing import NamedTuple

import numpy as np


class CircularStats(NamedTuple):
    weight_sum: np.ndarray
    sin_sum: np.ndarray
    cos_sum: np.ndarray
    mean: np.ndarray
    concentration: np.ndarray
    valid: np.ndarray
    relative: np.ndarray
    relative_valid: np.ndarray
    unwrapped: np.ndarray
    history_valid: np.ndarray


def _wrap(value, period):
    phase = np.fmod(value, period)
    half = period / 2
    return np.where(phase <= -half, phase + period, np.where(phase > half, phase - period, phase))


def run(
    samples, group_ids, periods, *, weights=None, mask=None, unwrapped=None, history_valid=None, reset_ids=()
) -> CircularStats:
    """Reduce (E,C) samples using C group ids and G positive periods.

    Only finite, selected samples with finite positive weight contribute.
    Weights and boolean mask may be shared (C,) or per reading (E,C).
    Mean and relative (sample minus group mean) use (-P/2,P/2], as do
    history increments. Relative and relative_valid are (E,C); all other
    results are (E,G). All phases use the input units, not turns.

    Empty groups and resultants <= 8 eps times total weight have no direction:
    mean, concentration and relative are zero, and history holds. Pass back
    unwrapped and history_valid together with unchanged periods. Reset rows
    before updating; the first valid direction starts at its principal mean.
    Inputs are never modified.
    """
    if samples.ndim != 2 or samples.dtype not in (np.float32, np.float64):
        raise ValueError("expected float32 or float64 samples (E,C)")
    nenv, width = samples.shape
    dtype = samples.dtype
    periods = np.atleast_1d(np.asarray(periods, dtype=dtype))
    if periods.ndim != 1 or not periods.size or not np.all(np.isfinite(periods) & (periods > 0)):
        raise ValueError("periods must be a nonempty vector of finite positive values")
    groups = np.asarray(group_ids)
    reset = np.asarray(reset_ids)
    for ids, limit in ((groups, periods.size), (reset, nenv)):
        if ids.ndim != 1 or (ids.size and (ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= limit))):
            raise ValueError("expected one-dimensional integer ids in range")
    if groups.size != width:
        raise ValueError("expected one group id per channel")
    groups = groups.astype(np.intp, copy=False)
    shape = (nenv, periods.size)
    if unwrapped is None and history_valid is None:
        previous = np.zeros(shape, dtype)
        known = np.zeros(shape, bool)
    else:
        if unwrapped is None or unwrapped.shape != shape or unwrapped.dtype != dtype:
            raise ValueError("unwrapped must match group shape and precision")
        if history_valid is None or history_valid.shape != shape or history_valid.dtype != np.bool_:
            raise ValueError("expected boolean history_valid (E,G)")
        known = history_valid.copy()
        known[reset.astype(np.intp)] = False
        previous = np.where(known, unwrapped, 0)
        if not np.isfinite(previous).all():
            raise ValueError("valid history must be finite")

    weights = np.ones(width, dtype) if weights is None else np.asarray(weights, dtype=dtype)
    mask = np.ones(width, bool) if mask is None else np.asarray(mask)
    if mask.dtype != np.bool_ or any(array.shape not in ((width,), samples.shape) for array in (weights, mask)):
        raise ValueError("expected weights and boolean mask per channel or reading")
    selected = mask & np.isfinite(samples) & np.isfinite(weights) & (weights > 0)
    weight = np.where(selected, weights, 0)
    period = periods[groups]
    phase = _wrap(np.where(selected, samples, 0), period)
    outer = np.abs(phase) > period / 4
    acute = np.where(outer, period / 2 - np.abs(phase), np.abs(phase))
    radians = (acute / period) * (2 * np.pi)

    def reduce_channels(values, operation=np.add, initial=0):
        result = np.full(shape, initial, dtype)
        operation.at(result.T, groups, values.T)
        return result

    total = reduce_channels(weight)
    sine = reduce_channels(weight * np.copysign(np.sin(radians), phase))
    projection = np.where(np.abs(phase) == period / 4, 0, np.cos(radians))
    cosine = reduce_channels(weight * np.where(outer, -projection, projection))
    length = np.hypot(sine, cosine)
    valid = length > 8 * np.finfo(dtype).eps * total
    concentration = np.divide(length, total, out=np.zeros_like(total), where=valid)
    mean = _wrap(np.arctan2(sine, cosine) / (2 * np.pi) * periods, periods)
    anchor = reduce_channels(np.where(selected, phase, -np.inf), np.maximum, -np.inf)
    offset = anchor[:, groups] - phase
    off_axis = selected & (offset != 0) & (offset != period / 2)
    balance = reduce_channels(np.where(offset == 0, weight, -weight))
    axis_mean = np.where(balance > 0, anchor, anchor - periods / 2)
    mean = np.where(reduce_channels(off_axis) == 0, axis_mean, mean)
    mean = np.where(valid, mean, 0)
    relative_valid = selected & valid[:, groups]
    relative = np.where(relative_valid, _wrap(phase - mean[:, groups], period), 0)
    delta = _wrap(mean - _wrap(previous, periods), periods)
    updated = np.where(valid, previous + delta, previous)
    return CircularStats(
        total, sine, cosine, mean, np.minimum(concentration, 1), valid,
        relative, relative_valid, updated, known | valid,
    )
