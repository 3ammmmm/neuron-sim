"""Independent scalar random-walk estimates."""

from typing import NamedTuple

import numpy as np


class FusionState(NamedTuple):
    estimate: np.ndarray
    variance: np.ndarray
    initialized: np.ndarray


class FusionResult(NamedTuple):
    state: FusionState
    weights: np.ndarray
    contribution: np.ndarray
    count: np.ndarray


def _mask(value, shape, default):
    mask = np.full(shape, default) if value is None else np.asarray(value)
    if mask.shape != shape or mask.dtype != np.bool_:
        raise ValueError(f"expected boolean mask of shape {shape}")
    return mask


def scalar_observation_fusion(observation, dt, process_variance, bias, measurement_variance, *,
                              valid=None, state=None, active=None, reset=None) -> FusionResult:
    """Fuse one frame without changing inputs. Pass result.state back next frame.

    observation and optional valid are [environment, channel, source]. Parameters
    broadcast to [environment, channel] (dt and process variance rate) or the
    observation shape (bias and measurement variance). All parameters must be
    finite even for missing data. Negative times/rates/state variances and
    nonpositive measurement variances raise ValueError.

    reset[E] clears rows before active[E] gates prediction and measurement.
    Predict P + dt * rate for initialized channels; zero means an exact prior.
    Ignore masked and nonfinite readings. Until first data, state is zero/false.
    count excludes the prior. Each contribution is weight * (reading - bias);
    the remaining weight belongs to the predicted estimate.
    """
    observation = np.asarray(observation)
    dtype = observation.dtype
    if observation.ndim != 3 or dtype not in (np.float32, np.float64):
        raise ValueError("expected float32 or float64 observation[E,C,S]")
    shape = observation.shape[:2]
    active = _mask(active, shape[:1], True)
    reset = _mask(reset, shape[:1], False)
    valid = _mask(valid, observation.shape, True)

    def parameter(value, target):
        array = np.asarray(value)
        if array.dtype.kind not in 'iuf':
            raise ValueError("expected real parameters")
        array = array.astype(dtype, copy=False)
        if not np.all(np.isfinite(array)):
            raise ValueError("expected finite parameters")
        return np.broadcast_to(array, target)

    dt = parameter(dt, shape)
    rate = parameter(process_variance, shape)
    bias = parameter(bias, observation.shape)
    noise = parameter(measurement_variance, observation.shape)
    if np.any(dt < 0) or np.any(rate < 0) or np.any(noise <= 0):
        raise ValueError("expected nonnegative dt and process variance, positive measurement variance")

    if state is None:
        state = FusionState(np.zeros(shape, dtype), np.zeros(shape, dtype), np.zeros(shape, bool))
    if not isinstance(state, FusionState) or any(
        not isinstance(field, np.ndarray) or field.shape != shape or field.dtype != expected
        for field, expected in zip(state, (dtype, dtype, np.bool_), strict=True)
    ):
        raise ValueError("incompatible fusion state")
    if (not np.all(np.isfinite(state.estimate)) or not np.all(np.isfinite(state.variance))
            or np.any(state.variance < 0)):
        raise ValueError("expected finite state with nonnegative variance")

    known = state.initialized & ~reset[:, None]
    previous = np.where(known, state.estimate, 0)
    predicted = np.where(known, state.variance, 0)
    advancing = known & active[:, None]
    predicted[advancing] += dt[advancing] * rate[advancing]
    used = valid & np.isfinite(observation) & active[:, None, None]
    count = np.count_nonzero(used, axis=-1)
    update = (count > 0) & (~known | (predicted > 0))

    scale = np.min(noise, axis=-1, where=used, initial=np.inf)
    scale = np.where(update, np.minimum(scale, np.where(known, predicted, np.inf)), 0)
    prior = np.divide(scale, predicted, out=np.zeros_like(scale), where=known & update)
    source = np.divide(scale[..., None], noise, out=np.zeros_like(observation), where=used)
    total = np.where(update, prior + source.sum(axis=-1), 1)
    weights = source / total[..., None]
    corrected = np.subtract(observation, bias, out=np.zeros_like(observation), where=used)
    contribution = weights * corrected
    estimate = np.where(update, (prior / total) * previous + contribution.sum(axis=-1), previous)
    variance = np.where(update, scale / total, predicted)
    return FusionResult(FusionState(estimate, variance, known | update), weights, contribution, count)
