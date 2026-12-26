"""Per-channel second-order filtering before observation decimation."""

from typing import NamedTuple

import numpy as np


class DecimatorResult(NamedTuple):
    history: np.ndarray
    phase: np.ndarray
    value: np.ndarray
    valid: np.ndarray


def _counter(data, shapes, name):
    data = np.asarray(data)
    if data.shape not in shapes or data.dtype.kind not in "iu":
        raise ValueError(f"invalid {name} shape or integer dtype")
    data = data.astype(np.int64)
    if np.any(data < 0):
        raise ValueError(f"{name} must fit a nonnegative int64")
    return data


def run(obs, coeff, period, sample_valid, history=None, phase=None, *, emit_phase=0, active=None, reset=None):
    """Process one (E,C) float32/64 frame without modifying inputs.

    coeff is (C,5) or (E,C,5): b0,b1,b2,a1,a2 with a0=1. Pass back
    history (E,C,4) ordered x[-1],x[-2],y[-1],y[-2] and next phase
    (E,C). Both default to zeros. Boolean reset (E,) clears both first.

    Only active environments (default all) with a true sample_valid (E,C)
    filter and advance. For each such sample reduce phase modulo the current
    period, emit the new y at emit_phase, then increment modulo period.
    Period and emit_phase may change each call and be scalar, (C,) or (E,C).
    Non-deliveries have value zero and valid false, both outputs (E,C).
    coeff must be finite after the cast to the frame precision.
    """
    obs = np.asarray(obs)
    if obs.ndim != 2 or obs.dtype not in (np.float32, np.float64):
        raise ValueError("expected a float32 or float64 observation frame")
    nenv, width = obs.shape
    with np.errstate(over="ignore", invalid="ignore"):
        coeff = np.asarray(coeff, dtype=obs.dtype)
    if coeff.shape not in ((width, 5), (*obs.shape, 5)):
        raise ValueError("expected five coefficients per channel")
    # A non-finite coefficient, or one that overflows the frame precision, would make every value NaN.
    if not np.isfinite(coeff).all():
        raise ValueError(f"coeff must be finite in the frame precision ({obs.dtype})")
    shapes = ((), (width,), obs.shape)
    period = _counter(period, shapes, "period")
    emit_phase = _counter(emit_phase, shapes, "emit_phase")
    if np.any(period == 0) or np.any(emit_phase >= period):
        raise ValueError("require 0 <= emit_phase < period")
    sample_valid = np.asarray(sample_valid)
    active = np.ones(nenv, bool) if active is None else np.asarray(active)
    reset = np.zeros(nenv, bool) if reset is None else np.asarray(reset)
    for mask, shape in ((sample_valid, obs.shape), (active, (nenv,)), (reset, (nenv,))):
        if mask.shape != shape or mask.dtype != np.bool_:
            raise ValueError(f"expected a boolean mask of shape {shape}")

    state = np.zeros((*obs.shape, 4), obs.dtype) if history is None else np.array(history, copy=True)
    if state.shape != (*obs.shape, 4) or state.dtype != obs.dtype:
        raise ValueError("history must match the frame and have four entries per channel")
    clock = np.zeros(obs.shape, np.int64) if phase is None else _counter(phase, (obs.shape,), "phase")
    state[reset] = 0
    clock[reset] = 0
    take = active[:, None] & sample_valid
    sample = obs[take]
    b0, b1, b2, a1, a2 = np.broadcast_to(coeff, (*obs.shape, 5))[take].T
    x1, x2, y1, y2 = state[take].T
    filtered = b0 * sample + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
    state[take] = np.stack((sample, x1, filtered, y1), axis=-1)

    current = clock % period
    valid = take & (current == emit_phase)
    clock[take] = ((current + 1) % period)[take]
    value = np.where(valid, state[..., 2], obs.dtype.type(0))
    return DecimatorResult(state, clock, value, valid)
