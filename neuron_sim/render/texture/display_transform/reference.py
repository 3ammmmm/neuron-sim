"""Batched linear-light to display conversion."""

from typing import NamedTuple

import numpy as np


class DisplayTransform(NamedTuple):
    exposed: np.ndarray
    mapped: np.ndarray
    encoded: np.ndarray
    alpha: np.ndarray
    rgba8: np.ndarray | None


def display_transform(linear_rgb, exposure, valid, *, quantize=False):
    """Convert (E,C,...,3) RGB with (C,) or (E,C) linear camera gains.

    Missing pixels, nonfinite RGB triples and nonfinite gains give transparent
    black at every stage. Otherwise alpha is one. Clamp negative components
    and gains to zero and saturate product overflow at the dtype maximum.
    Map each exposed component x to t=x/(1+x), then encode sRGB as 12.92*t
    through 0.0031308, else 1.055*t**(1/2.4)-0.055. Optional RGBA8 rounds
    scaled channels to nearest (ties up), retaining all floating outputs.
    """
    if valid.ndim < 2 or linear_rgb.shape != (*valid.shape, 3):
        raise ValueError("expected (E,C,...) validity and matching RGB triples")
    if exposure.shape not in (valid.shape[1:2], valid.shape[:2]):
        raise ValueError("expected (C,) or (E,C) exposure")
    dtype = linear_rgb.dtype
    if dtype not in (np.float32, np.float64) or exposure.dtype != dtype or valid.dtype != np.bool_:
        raise TypeError("expected matching float32 or float64 RGB and exposure, and boolean validity")

    gain = exposure.reshape(exposure.shape + (1,) * (valid.ndim - 2))
    hit = valid & np.isfinite(gain) & np.isfinite(linear_rgb).all(axis=-1)
    alpha = hit.astype(dtype)
    exposed = np.zeros_like(linear_rgb)
    with np.errstate(over="ignore", under="ignore"):
        np.multiply(np.maximum(linear_rgb, 0), np.maximum(gain[..., None], 0), out=exposed, where=hit[..., None])
        np.minimum(exposed, np.finfo(dtype).max, out=exposed)
        mapped = exposed / (1 + exposed)
        encoded = np.where(mapped <= 0.0031308, 12.92 * mapped, 1.055 * mapped ** (1 / 2.4) - 0.055)
    encoded = np.clip(encoded, 0, 1)
    rgba8 = None
    if quantize:
        scaled = np.concatenate((encoded, alpha[..., None]), axis=-1) * 255
        lower = np.floor(scaled)
        rgba8 = (lower + (scaled - lower >= 0.5)).astype(np.uint8)
    return DisplayTransform(exposed, mapped, encoded, alpha, rgba8)
