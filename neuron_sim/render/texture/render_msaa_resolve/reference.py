"""Resolve supplied linear multisample buffers in independent camera views."""

from typing import NamedTuple

import numpy as np


class MsaaResolve(NamedTuple):
    linear_rgb: np.ndarray
    coverage: np.ndarray
    depth: np.ndarray
    geomid: np.ndarray
    matid: np.ndarray
    valid: np.ndarray


def render_msaa_resolve(linear_rgb, covered, depth, geomid, matid, background):
    """Reduce (E,C,...,S) samples; RGB appends three linear channels.

    Background RGB is global, per camera (C,3), per view (E,C,3) or per pixel.
    Each covered sample with finite RGB, positive finite axial depth and
    nonnegative IDs contributes its color; every other slot contributes the
    background. Coverage is the fraction contributing foreground. Pick one
    record by depth, then geomid, then sample order. Empty pixels (including
    S=0) return background, zero coverage, -1 depth and IDs, and False.
    """
    shape = depth.shape
    if depth.ndim < 3 or any(field.shape != shape for field in (covered, geomid, matid)):
        raise ValueError("expected matching (E,C,...,S) sample buffers")
    if linear_rgb.shape != (*shape, 3):
        raise ValueError("expected three channels per sample")
    if covered.dtype != np.bool_ or geomid.dtype.kind != 'i' or matid.dtype.kind != 'i':
        raise TypeError("expected boolean coverage and signed integer IDs")
    if depth.dtype not in (np.float32, np.float64) or any(
        field.dtype != depth.dtype for field in (linear_rgb, background)
    ):
        raise TypeError("RGB, depth and background must share float32 or float64 precision")

    pixels = shape[:-1]
    if background.shape in ((3,), (shape[1], 3), (*shape[:2], 3)):
        background = np.broadcast_to(background, (*shape[:2], 3))
        background = background.reshape(*shape[:2], *(1 for _ in pixels[2:]), 3)
    elif background.shape != (*pixels, 3):
        raise ValueError("expected global, camera, view or pixel background RGB")
    if not np.isfinite(background).all():
        raise ValueError("background must be finite")
    background = np.broadcast_to(background, (*pixels, 3))
    if not shape[-1]:
        return MsaaResolve(
            background.copy(), np.zeros(pixels, depth.dtype), np.full(pixels, -1, depth.dtype),
            np.full(pixels, -1, geomid.dtype), np.full(pixels, -1, matid.dtype), np.zeros(pixels, bool),
        )

    eligible = covered & (geomid >= 0) & (matid >= 0) & (depth > 0) & np.isfinite(depth)
    eligible &= np.isfinite(linear_rgb).all(axis=-1)
    coverage = eligible.mean(axis=-1, dtype=depth.dtype)
    colors = np.where(eligible[..., None], linear_rgb, background[..., None, :])
    rgb = colors.mean(axis=-2)

    nearest = np.min(depth, axis=-1, where=eligible, initial=np.inf, keepdims=True)
    tied = eligible & (depth == nearest)
    first = np.min(geomid, axis=-1, where=tied, initial=np.iinfo(geomid.dtype).max, keepdims=True)
    slot = np.argmax(tied & (geomid == first), axis=-1, keepdims=True)
    valid = np.isfinite(nearest[..., 0])

    def select(field):
        return np.where(valid, np.take_along_axis(field, slot, axis=-1)[..., 0], -1)

    return MsaaResolve(np.where(valid[..., None], rgb, background), coverage,
                       select(depth), select(geomid), select(matid), valid)
