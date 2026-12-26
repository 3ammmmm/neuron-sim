"""Running population statistics shared across environments, independently per channel."""

from typing import NamedTuple

import numpy as np


class StatsResult(NamedTuple):
    count: np.ndarray
    mean: np.ndarray
    m2: np.ndarray
    variance: np.ndarray
    normalized: np.ndarray
    valid: np.ndarray
    bad: np.ndarray


def observation_stats(obs, count, mean, m2, *, mask=None, update=True, clip=None) -> StatsResult:
    """Merge a (nenv, width) frame without mutating inputs; start with zero vectors.

    Pass count, mean and centered sum of squares m2 back on the next call.
    A boolean mask selects rows or individual entries. Any selected nonfinite
    reading excludes its entire environment. Invalid entries output zero.

    Normalize with the returned statistics (post-merge, or unchanged when
    update=False). Population variance is m2/count, zero for unseen channels.
    Use unit scale for zero variance, then optionally clip to [-clip, clip].
    """
    dtype = obs.dtype
    if obs.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError("obs must be a float32 or float64 frame")
    nenv, width = obs.shape
    if count.shape != (width,) or count.dtype.kind not in "iu" or np.any(count < 0):
        raise ValueError("count must be a nonnegative integer vector per channel")
    for field in (mean, m2):
        if field.shape != (width,) or field.dtype != dtype or not np.isfinite(field).all():
            raise ValueError("mean and m2 must be finite channel vectors matching obs precision")
    if np.any(m2 < 0) or np.any((count == 0) & ((mean != 0) | (m2 != 0))):
        raise ValueError("m2 must be nonnegative and unseen channels must start at zero")
    if clip is not None:
        clip = np.asarray(clip, dtype=dtype)
        if clip.ndim or not np.isfinite(clip) or clip < 0:
            raise ValueError("clip must be a finite nonnegative scalar")
    mask = np.ones(nenv, dtype=bool) if mask is None else np.asarray(mask)
    if mask.dtype != np.bool_ or mask.shape not in ((nenv,), obs.shape):
        raise ValueError("mask must select environments or individual readings")
    if mask.ndim == 1:
        mask = mask[:, None]
    bad = np.any(mask & ~np.isfinite(obs), axis=1)
    valid = np.broadcast_to(mask, obs.shape) & ~bad[:, None]

    total, center, squares = count.copy(), mean.copy(), m2.copy()
    if update and valid.any():
        added = valid.sum(axis=0)
        if np.any(added > np.iinfo(count.dtype).max - count):
            raise OverflowError("channel count overflow")
        total += added.astype(count.dtype)
        size = added.astype(dtype)
        anchor = np.where(added > 0, obs[valid.argmax(axis=0), np.arange(width)], 0)
        offsets = np.subtract(obs, anchor, where=valid, out=np.zeros_like(obs))
        batch_mean = anchor + offsets.sum(axis=0) / np.maximum(size, 1)
        residual = np.subtract(obs, batch_mean, where=valid, out=np.zeros_like(obs))
        delta = np.where(added > 0, batch_mean - mean, 0)
        weight = size / np.maximum(total.astype(dtype), 1)
        center += delta * weight
        cross = delta * (count.astype(dtype) * weight) * delta
        squares += (residual * residual).sum(axis=0) + cross

    variance = squares / np.maximum(total.astype(dtype), 1)
    scale = np.sqrt(np.where(variance > 0, variance, 1))
    normalized = np.subtract(obs, center, where=valid, out=np.zeros_like(obs)) / scale
    if clip is not None:
        np.clip(normalized, -clip, clip, out=normalized)
    return StatsResult(total, center, squares, variance, normalized, valid, bad)
