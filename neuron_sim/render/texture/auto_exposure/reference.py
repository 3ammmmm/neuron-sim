"""Per-camera histogram metering in linear light."""

from typing import NamedTuple

import numpy as np


class AutoExposure(NamedTuple):
    histogram: np.ndarray
    target: np.ndarray
    exposure: np.ndarray


def _histogram(linear_rgb, valid):
    dtype = linear_rgb.dtype
    hit = valid & np.isfinite(linear_rgb).all(axis=-1)
    with np.errstate(under="ignore", over="ignore"):
        rgb = np.maximum(linear_rgb[hit], 0)
        luminance = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=dtype)
    edges = np.exp2(np.arange(-15.875, 16, 0.25, dtype=dtype))
    index = np.searchsorted(edges, luminance, side="right") + (luminance > 0)
    histogram = np.zeros((*valid.shape[:2], len(edges) + 2), np.int64)
    env, camera = np.nonzero(hit)[:2]
    np.add.at(histogram, (env, camera, index), 1)
    return histogram


def adapt(
    linear_rgb, valid, previous=None, *, dt, reset=False, low=0.02, high=0.98,
    min_exposure=1 / 64, max_exposure=64, tau_bright=0.25, tau_dark=1.0,
):
    """Return raw counts, target gain and next linear gain for each (E,C).

    valid (E,C,...) excludes padding; linear_rgb adds three channels. Drop
    nonfinite triples and clamp negative channels before Rec.709 metering.
    Bin 0 is black; bins 1..129 round log2 luminance to the nearest quarter
    stop in [-16,16], ties up. Keep sorted ranks [floor(low*N), ceil(high*N)).
    Aim for 0.18 divided by their geometric mean (black counts as -16 stops,
    an entirely black selection requests maximum gain).

    previous is the last exposure (E,C). A brighter scene (lower target)
    uses tau_bright, a darker one tau_dark, in the same units as dt. First
    frame, nonfinite history or boolean reset (scalar or E,C) snaps to target.
    Empty views hold bounded history, or bounded unity without history.
    """
    shape = valid.shape[:2]
    dtype = linear_rgb.dtype
    if valid.ndim < 2 or linear_rgb.shape != (*valid.shape, 3):
        raise ValueError("expected (E,C,...) validity and matching RGB triples")
    if dtype not in (np.float32, np.float64) or valid.dtype != np.bool_:
        raise TypeError("expected float32 or float64 RGB and boolean validity")
    reset = np.asarray(reset)
    if reset.dtype != np.bool_ or reset.shape not in ((), shape):
        raise ValueError("expected scalar or (E,C) boolean reset")
    if previous is None:
        previous = np.ones(shape, dtype)
        reset = True
    if previous.shape != shape or previous.dtype != dtype:
        raise ValueError("expected (E,C) history matching RGB precision")
    if not 0 <= low < high <= 1:
        raise ValueError("expected 0 <= low < high <= 1")
    params = np.array([dt, tau_bright, tau_dark, min_exposure, max_exposure], dtype=dtype)
    dt, tau_bright, tau_dark, lower, upper = params
    if not np.isfinite(params).all() or dt < 0 or min(tau_bright, tau_dark) <= 0 or not 0 < lower <= upper:
        raise ValueError("expected finite nonnegative dt, positive time constants and ordered positive gains")

    histogram = _histogram(linear_rgb, valid)
    end = histogram.cumsum(axis=-1)
    count = end[..., -1:]
    start_rank = np.floor(low * count).astype(np.int64)
    stop_rank = np.ceil(high * count).astype(np.int64)
    kept = np.maximum(0, np.minimum(end, stop_rank) - np.maximum(end - histogram, start_rank))
    stops = np.arange(-16.25, 16.25, 0.25, dtype=dtype)
    stops[0] = -16
    total = kept.sum(axis=-1)
    mean = (kept.astype(dtype) @ stops) / np.maximum(total, 1).astype(dtype)
    target = np.clip(0.18 * np.exp2(-mean), lower, upper)
    target = np.where(kept[..., 0] == total, upper, target)

    fresh = reset | ~np.isfinite(previous)
    history = np.clip(np.where(fresh, 1, previous), lower, upper)
    target = np.where(total == 0, history, target)
    falling = target < history
    tau = np.where(falling, tau_bright, tau_dark)
    with np.errstate(under="ignore", over="ignore"):
        rate = -dt / tau
        delta = target - history
        updated = np.where(falling, target - delta * np.exp(rate), history - delta * np.expm1(rate))
    exposure = np.where(fresh, target, history if dt == 0 else np.clip(updated, lower, upper))
    return AutoExposure(histogram, target, exposure)
