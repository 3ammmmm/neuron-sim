"""Complete-case channel covariance for independent environment/group pairs."""

from typing import NamedTuple

import numpy as np


def _reset_indices(reset_ids, nenv):
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and (ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids >= nenv))):
        raise ValueError("reset_ids must be a vector of in-range environment indices")
    return ids


class ChannelMoments(NamedTuple):
    """Counts (E,G), means (E,G,C) and unnormalized centered products (E,G,C,C)."""

    count: np.ndarray
    mean: np.ndarray
    m2: np.ndarray

    def covariance(self, ddof=1):
        """Return sample (1) or population (0) covariance and (E,G) sufficiency flags."""
        if ddof not in (0, 1):
            raise ValueError("ddof must be 0 or 1")
        valid = self.count > ddof
        divisor = (self.count - ddof).astype(self.mean.dtype)[..., None, None]
        result = np.divide(self.m2, divisor, where=valid[..., None, None], out=np.zeros_like(self.m2))
        return result, valid

    def reset(self, reset_ids):
        """Clear all groups of the specified environments in an independent copy."""
        ids = _reset_indices(reset_ids, len(self.count))
        result = ChannelMoments(*(field.copy() for field in self))
        if ids.size:
            for field in result:
                field[ids] = 0
        return result

    def merge(self, other):
        """Combine two disjoint histories returned by run without changing either."""
        for left, right in zip(self, other, strict=True):
            if left.shape != right.shape or left.dtype != right.dtype:
                raise ValueError("history shapes and dtypes must match")
        if np.any(self.count > np.iinfo(np.int64).max - other.count):
            raise OverflowError("sample count overflow")
        count = self.count + other.count
        mean, m2 = self.mean.copy(), self.m2.copy()
        first = (self.count == 0) & (other.count > 0)
        mean[first], m2[first] = other.mean[first], other.m2[first]
        both = (self.count > 0) & (other.count > 0)
        delta = other.mean[both] - mean[both]
        weight = other.count[both].astype(mean.dtype) / count[both].astype(mean.dtype)
        mean[both] += delta * weight[:, None]
        scale = self.count[both].astype(mean.dtype) * weight
        correction = delta[:, :, None] * delta[:, None, :] * scale[:, None, None]
        m2[both] += other.m2[both] + correction
        return ChannelMoments(count, mean, m2)


def run(obs, state=None, *, mask=None, reset_ids=()) -> ChannelMoments:
    """Accumulate (environment, sample, group, channel) data after optional resets.

    Pass the previous result as state. A sample contributes to a group only
    when all its channels are finite and selected by the boolean mask (per
    reading or per sample/group). Zero-width groups never contribute. Empty
    histories have all fields zero; no new samples preserve the prior state.
    """
    if obs.ndim != 4 or obs.dtype not in (np.float32, np.float64):
        raise ValueError("expected float32 or float64 obs (E,B,G,C)")
    valid = np.isfinite(obs).all(axis=-1) & (obs.shape[-1] > 0)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.shape not in (obs.shape, valid.shape):
            raise ValueError("expected boolean mask (E,B,G,C) or (E,B,G)")
        valid &= mask.all(axis=-1) if mask.ndim == 4 else mask

    count = valid.sum(axis=1, dtype=np.int64)
    selected = np.where(valid[..., None], obs, 0)
    mean = selected.sum(axis=1) / np.maximum(count, 1).astype(obs.dtype)[..., None]
    np.subtract(selected, mean[:, None], out=selected, where=valid[..., None])
    centered = selected.swapaxes(1, 2)
    batch = ChannelMoments(count, mean, centered.swapaxes(-1, -2) @ centered)
    if state is not None and np.size(reset_ids):
        state = state.reset(reset_ids)
    else:
        _reset_indices(reset_ids, len(obs))
    return batch if state is None else state.merge(batch)
