"""Exact batched Ornstein-Uhlenbeck drift with sample-and-hold readings."""

import numpy as np


def sensor_drift_process(observation, drift, published, correlation_time, stationary_variance,
                         elapsed, sample, due, missing, frozen, reset):
    """Return (next_drift, next_published), leaving all inputs unchanged.

    Observation, both histories and caller-supplied standard normal samples
    are matching (E, C) float32 or float64 frames. Correlation time and
    stationary variance are (C,). Elapsed time since the last physical
    update is scalar, (E,) or (E, C), in the same units as correlation time.

    Clear both histories on reset (E,) first. Frozen entries hold both;
    otherwise drift advances even between samples and through outages.
    Only due, present, finite observations publish observation + new drift.
    Due, missing and frozen are boolean (E, C) masks. Zero time permits
    publication without advancing drift. Feed both results back next call.
    """
    observation, drift, published, sample = map(np.asarray, (observation, drift, published, sample))
    dtype = observation.dtype
    if observation.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError("expected a float32 or float64 observation frame")
    shape = observation.shape
    nenv, nchannel = shape
    if any(frame.shape != shape or frame.dtype != dtype for frame in (drift, published, sample)):
        raise ValueError("drift, published and sample must match observation")
    due, missing, frozen, reset = map(np.asarray, (due, missing, frozen, reset))
    if any(mask.shape != shape or mask.dtype != np.bool_ for mask in (due, missing, frozen)):
        raise ValueError("expected boolean due, missing and frozen frames")
    if reset.shape != (nenv,) or reset.dtype != np.bool_:
        raise ValueError("expected a boolean reset bit per environment")

    tau = np.asarray(correlation_time, dtype=dtype)
    variance = np.asarray(stationary_variance, dtype=dtype)
    elapsed = np.asarray(elapsed, dtype=dtype)
    if tau.shape != (nchannel,) or not np.all(np.isfinite(tau) & (tau > 0)):
        raise ValueError("expected finite positive correlation time per channel")
    if variance.shape != (nchannel,) or not np.all(np.isfinite(variance) & (variance >= 0)):
        raise ValueError("expected finite nonnegative stationary variance per channel")
    if elapsed.shape not in ((), (nenv,), shape) or not np.all(np.isfinite(elapsed) & (elapsed >= 0)):
        raise ValueError("expected finite nonnegative elapsed time per frame, environment or entry")
    if elapsed.ndim == 1:
        elapsed = elapsed[:, None]

    next_drift = drift.copy()
    next_published = published.copy()
    next_drift[reset] = 0
    next_published[reset] = 0
    advance = ~frozen & (elapsed > 0)
    with np.errstate(over="ignore", under="ignore"):
        exponent = -elapsed / tau
        decay = np.exp(exponent)
        scale = np.sqrt(variance * -np.expm1(2 * exponent))
    np.multiply(next_drift, decay, out=next_drift, where=advance)
    noisy = advance & (variance > 0)
    innovation = np.multiply(scale, sample, where=noisy, out=np.zeros_like(sample))
    np.add(next_drift, innovation, out=next_drift, where=noisy)
    publish = due & ~missing & ~frozen & np.isfinite(observation)
    np.add(observation, next_drift, out=next_published, where=publish)
    return next_drift, next_published
