"""Single-frame depth measurements with caller-supplied random samples."""

from typing import NamedTuple

import numpy as np


class DepthMeasurement(NamedTuple):
    depth: np.ndarray
    valid: np.ndarray
    input_valid: np.ndarray
    invalid: np.ndarray
    dropped: np.ndarray
    clipped_near: np.ndarray
    clipped_far: np.ndarray


def depth_measurement_randomization(depth, valid, bounds, noise_base, noise_slope, drop_probability,
                                    levels, noise_sample, drop_sample) -> DepthMeasurement:
    """Measure float32/64 depth (E, ...) without mutation or internal draws.

    Boolean valid and both same-precision samples match depth. Bounds are
    (E, 2); base, slope, probability and integer level count are (E,).
    Preserve the supplied bit separately. Reject masked, nonfinite and
    nonpositive inputs first; drop remaining pixels if uniform [0,1) < p.
    Both missing paths return -1 without clipping flags. For survivors add
    (base + slope * true_depth) * noise_sample, flag strict excursions,
    clip, then round to the nearest of levels evenly spaced distances
    including near and far. Half steps round toward far in frame precision.
    """
    depth, valid, noise_sample, drop_sample = map(np.asarray, (depth, valid, noise_sample, drop_sample))
    dtype = depth.dtype
    if depth.ndim < 1 or dtype not in (np.float32, np.float64):
        raise ValueError("expected batched float32 or float64 depth")
    if valid.shape != depth.shape or valid.dtype != np.bool_:
        raise ValueError("expected a boolean validity bit per depth")
    for sample in (noise_sample, drop_sample):
        if sample.shape != depth.shape or sample.dtype != dtype or not np.all(np.isfinite(sample)):
            raise ValueError("expected finite samples matching depth")
    if np.any((drop_sample < 0) | (drop_sample >= 1)):
        raise ValueError("drop samples must be in [0, 1)")

    nenv = depth.shape[0]
    bounds = np.asarray(bounds, dtype=dtype)
    if bounds.shape != (nenv, 2) or not np.all(np.isfinite(bounds)):
        raise ValueError("expected finite near and far bounds per environment")
    near, far = bounds.T
    if np.any((near < 0) | (near >= far)):
        raise ValueError("expected 0 <= near < far")
    levels = np.asarray(levels)
    if (levels.shape != (nenv,) or levels.dtype.kind not in 'iu' or np.any(levels < 2)
            or np.any(levels > 2 ** np.finfo(dtype).nmant)):
        raise ValueError("expected at least two levels with representable half steps per environment")
    last = levels.astype(dtype) - 1
    step = (far - near) / last
    if np.any(step == 0):
        raise ValueError("distance step underflow")
    base, slope, probability = (np.asarray(value, dtype=dtype) for value in (noise_base, noise_slope, drop_probability))
    for field in (base, slope, probability):
        if field.shape != (nenv,) or not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError("expected finite nonnegative parameters per environment")
    if np.any(probability > 1):
        raise ValueError("drop probability must not exceed one")

    shape = (nenv,) + (1,) * (depth.ndim - 1)
    near, far, step, last = (field.reshape(shape) for field in (near, far, step, last))
    invalid = ~valid | ~np.isfinite(depth) | (depth <= 0)
    dropped = ~invalid & (drop_sample < probability.reshape(shape))
    measured = ~(invalid | dropped)
    distance = np.where(measured, depth, 0)
    scale = base.reshape(shape) + slope.reshape(shape) * distance
    noisy = distance + scale * np.where(measured, noise_sample, 0)
    clipped_near = measured & (noisy < near)
    clipped_far = measured & (noisy > far)
    clipped = np.clip(noisy, near, far)
    position = (clipped - near) / step
    lower = np.floor(position)
    code = lower + (position - lower >= 0.5)
    reading = np.where((code >= last) | (clipped == far), far, near + code * step)
    return DepthMeasurement(np.where(measured, reading, -1), measured, valid.copy(), invalid, dropped,
                            clipped_near, clipped_far)
