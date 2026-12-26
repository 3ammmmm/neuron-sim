"""Simultaneous mixing of sensor channels with per-environment group gains."""

import numpy as np


def _gains(samples, limits, state, resample):
    if resample is None:
        resample = np.ones(samples.shape, bool)
    if resample.shape != samples.shape or resample.dtype != bool:
        raise ValueError('expected boolean resample (E,G)')
    if state is None:
        if not resample.all():
            raise ValueError('unselected groups require state')
        state = samples
    elif state.shape != samples.shape or state.dtype != samples.dtype:
        raise ValueError('state must match samples')
    unit = np.where(resample, samples, 0)
    if not np.all((unit >= 0) & (unit <= 1)):
        raise ValueError('selected samples must be in [0,1]')
    low, high = limits.T
    with np.errstate(over='ignore'):
        draw = np.clip((1 - unit) * low + unit * high, low, high)
    gains = np.where(resample, draw, state)
    if not np.all((gains >= low) & (gains <= high)):
        raise ValueError('retained gains outside group limits')
    return gains


def sensor_crosstalk_randomization(observation, groups, limits, samples, bounds, *,
                                   valid=None, enabled=None, state=None, resample=None):
    """Return reading, saturated, output_valid (E,C), matrix (E,C,C), gains (E,G).

    Integer groups[dst,src] indexes coefficient limits[G,2]; -1 means no
    link and is required on the diagonal (self gain is always one). Optional
    boolean enabled[C,C] or [E,C,C] gates cross-links only. Unit samples[E,G]
    interpolate group limits. Pass gains back as state to retain groups where
    boolean resample[E,G] is false (default: redraw all). All floats share
    observation[E,C] precision. No input is modified.

    Only nonzero coefficients require a finite, valid[E,C] source. Invalid
    sums return zero, unsaturated. Clip valid sums to bounds[C,2], marking
    only strict excursions as saturated.
    """
    dtype = observation.dtype
    if observation.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 observation (E,C)')
    nenv, channels = observation.shape
    if samples.ndim != 2 or len(samples) != nenv or samples.dtype != dtype:
        raise ValueError('expected matching samples (E,G)')
    ngroup = samples.shape[1]
    for interval, count in ((limits, ngroup), (bounds, channels)):
        if (interval.shape != (count, 2) or interval.dtype != dtype or not np.isfinite(interval).all()
                or np.any(interval[:, 0] > interval[:, 1])):
            raise ValueError('expected finite ordered intervals in observation precision')
    groups = np.asarray(groups)
    if (groups.shape != (channels, channels) or groups.dtype.kind != 'i' or np.any(groups < -1)
            or np.any(groups >= ngroup) or np.any(groups.diagonal() != -1)):
        raise ValueError('expected group indices (C,C) with -1 on the diagonal')
    gains = _gains(samples, limits, state, resample)
    matrix = np.zeros((nenv, channels, channels), dtype=dtype)
    dest, source = np.nonzero(groups >= 0)
    matrix[:, dest, source] = gains[:, groups[dest, source]]
    if enabled is not None:
        if enabled.dtype != bool or enabled.shape not in (groups.shape, matrix.shape):
            raise ValueError('expected boolean enabled (C,C) or (E,C,C)')
        matrix *= enabled
    diagonal = np.arange(channels)
    matrix[:, diagonal, diagonal] = 1

    available = np.isfinite(observation)
    if valid is not None:
        if valid.dtype != bool or valid.shape != observation.shape:
            raise ValueError('expected boolean valid (E,C)')
        available &= valid
    good = ~np.any((matrix != 0) & ~available[:, None, :], axis=-1)
    clean = np.where(available, observation, 0)
    with np.errstate(over='ignore', invalid='ignore'):
        mixed = np.sum(matrix * clean[:, None, :], axis=-1)
    good &= np.isfinite(mixed)
    low, high = bounds.T
    saturated = good & ((mixed < low) | (mixed > high))
    reading = np.where(good, np.clip(mixed, low, high), 0)
    return reading, saturated, good, matrix, gains
