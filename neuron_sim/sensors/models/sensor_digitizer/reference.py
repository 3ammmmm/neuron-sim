"""One frame of uniformly spaced digital sensor readings."""

from typing import NamedTuple

import numpy as np


class DigitizerResult(NamedTuple):
    value: np.ndarray
    code: np.ndarray
    saturated: np.ndarray
    missing: np.ndarray
    next_history: np.ndarray


def sensor_digitizer(observation, history, bounds, levels, hysteresis, missing, reset) -> DigitizerResult:
    """Digitize a float32 or float64 (environment, channel) frame without mutation.

    Each bounds pair spans levels uniformly spaced codes from 0 to levels-1.
    Use the nearest code (half steps round up in frame precision). With
    positive hysteresis, keep the old code within 0.5 + hysteresis steps
    inclusive; otherwise jump directly to the nearest code. Only strict
    range violations saturate. Hysteresis is in [0, 0.5) per channel.

    Integer history and boolean missing match the frame. Initialize history
    to -1 and feed back next_history. Boolean reset clears selected rows
    before sampling. Masked or nonfinite samples return NaN, -1 and no
    saturation, preserving the post-reset history. Invalid configuration,
    shapes or history (even on reset rows) raise ValueError.
    """
    observation, history, missing, reset = map(np.asarray, (observation, history, missing, reset))
    dtype = observation.dtype
    if observation.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError("expected a float32 or float64 observation frame")
    nenv, nchannel = observation.shape
    if missing.shape != observation.shape or missing.dtype != np.bool_:
        raise ValueError("expected a boolean missing bit per sample")
    if reset.shape != (nenv,) or reset.dtype != np.bool_:
        raise ValueError("expected a boolean reset bit per environment")
    levels = np.asarray(levels)
    if levels.shape != (nchannel,) or levels.dtype.kind not in "iu" or np.any(levels < 2):
        raise ValueError("expected at least two integer levels per channel")
    if np.any(levels > 2 ** np.finfo(dtype).nmant):
        raise ValueError("half steps must be representable in observation precision")
    if history.shape != observation.shape or history.dtype.kind != "i":
        raise ValueError("expected a signed integer history per sample")
    if np.any(history < -1) or np.any(history >= levels):
        raise ValueError("history must be -1 or a valid code")
    bounds, hysteresis = np.asarray(bounds, dtype=dtype), np.asarray(hysteresis, dtype=dtype)
    if bounds.shape != (nchannel, 2) or not np.all(np.isfinite(bounds)):
        raise ValueError("expected finite bounds per channel")
    if hysteresis.shape != (nchannel,) or not np.all((0 <= hysteresis) & (hysteresis < 0.5)):
        raise ValueError("expected hysteresis in [0, 0.5) per channel")
    lower, upper = bounds.T
    last = levels.astype(np.int64) - 1
    with np.errstate(over="ignore", under="ignore"):
        span = upper - lower
        step = span / last.astype(dtype)
    if not np.all(np.isfinite(step) & (step > 0)):
        raise ValueError("expected an increasing range with a finite positive step")

    previous = np.where(reset[:, None], -1, history)
    missing = missing | ~np.isfinite(observation)
    saturated = ~missing & ((observation < lower) | (observation > upper))
    sample = np.clip(np.where(missing, lower, observation), lower, upper)
    position = (sample - lower) / step
    position = np.where(sample == upper, last.astype(dtype), np.minimum(position, last.astype(dtype)))
    base = np.floor(position)
    nearest = base.astype(np.int64) + (position - base >= 0.5)
    distance = np.abs(position - previous.astype(dtype))
    hold = (previous >= 0) & (hysteresis > 0) & (distance - 0.5 <= hysteresis)
    selected = np.where(hold, previous, nearest)
    code = np.where(missing, -1, selected)
    interior = np.where(selected == last, 0, selected)
    value = lower + step * interior.astype(dtype)
    value = np.where(selected == 0, lower, np.where(selected == last, upper, value))
    value = np.where(missing, np.nan, value)
    return DigitizerResult(value, code, saturated, missing, np.where(missing, previous, code))
