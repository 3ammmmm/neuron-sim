"""Batched observation perturbations with caller-owned samples and state."""

import numpy as np


def observation_noise(observation, bias, noise_sample, drift_sample, noise_scale, drift_scale,
                      retention, bounds, mask, reset):
    """Return a perturbed frame and the next bias without modifying inputs.

    Observation, bias and both samples are matching float32 or float64
    (nenv, nchannel) arrays. Scales and retention are per channel, as are
    the inclusive (nchannel, 2) bounds. Boolean mask selects channels
    globally or per environment; boolean reset selects whole environments.

    Reset clears history first, including masked-out channels. Active bias
    becomes retention * history + drift_scale * drift_sample. Add this bias
    and then noise_scale * noise_sample to the observation, clipping only
    the final reading. Inactive channels pass through and hold history.
    noise_scale, drift_scale and retention must be finite after the cast to
    the frame precision, else ValueError naming the parameter.
    """
    dtype = observation.dtype
    if observation.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError("expected a float32 or float64 observation frame")
    nenv, nchannel = observation.shape
    for field in (bias, noise_sample, drift_sample):
        if field.shape != observation.shape or field.dtype != dtype:
            raise ValueError("bias and samples must match the observation frame")
    mask, reset = np.asarray(mask), np.asarray(reset)
    if mask.dtype != np.bool_ or mask.shape not in ((nchannel,), observation.shape):
        raise ValueError("expected a boolean channel mask")
    if reset.dtype != np.bool_ or reset.shape != (nenv,):
        raise ValueError("expected one boolean reset bit per environment")
    with np.errstate(over="ignore", invalid="ignore"):
        noise_scale, drift_scale, retention, bounds = (
            np.asarray(value, dtype=dtype) for value in (noise_scale, drift_scale, retention, bounds)
        )
    if any(value.shape != (nchannel,) for value in (noise_scale, drift_scale, retention)):
        raise ValueError("expected one noise scale, drift scale and retention per channel")
    # A non-finite parameter, or one that overflows the frame precision, would turn every reading into NaN.
    for name, value in (("noise_scale", noise_scale), ("drift_scale", drift_scale), ("retention", retention)):
        if not np.isfinite(value).all():
            raise ValueError(f"{name} must be finite in the frame precision ({dtype})")
    if bounds.shape != (nchannel, 2) or not np.all(bounds[:, 0] <= bounds[:, 1]):
        raise ValueError("expected ordered bounds per channel")

    next_bias = bias.copy()
    next_bias[reset] = 0
    np.multiply(next_bias, retention, out=next_bias, where=mask)
    np.add(next_bias, drift_scale * drift_sample, out=next_bias, where=mask)
    reading = observation.copy()
    np.add(reading, next_bias, out=reading, where=mask)
    np.add(reading, noise_scale * noise_sample, out=reading, where=mask)
    np.clip(reading, *bounds.T, out=reading, where=mask)
    return reading, next_bias
