"""One-shot dwell events on batched scalar observations."""

from typing import NamedTuple

import numpy as np


class DwellState(NamedTuple):
    generation: np.ndarray
    active: np.ndarray
    elapsed: np.ndarray
    fired: np.ndarray


class DwellResult(NamedTuple):
    state: DwellState
    pulse: np.ndarray


def view_dwell_events(observation, enter, exit, dwell, dt, *, generation, state=None, valid=None, reset=None):
    """Advance (environment, channel) events; pass result.state back in row order.

    enter, exit and dwell are scalars or channel vectors. On valid samples,
    enter at >= enter, leave at <= exit. Count the full scalar or per-row
    dt starting on entry. Pulse once at elapsed >= dwell, rearm on exit.
    Invalid or nonfinite samples freeze history without pulsing. A new row
    generation or reset clears history before sampling, even if invalid.
    Both masks accept per-row or per-reading bits.
    """
    observation = np.asarray(observation)
    dtype = observation.dtype
    if observation.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError("expected float32 or float64 observation matrix")
    nenv, channels = observation.shape
    generation = np.asarray(generation)
    if generation.shape != (nenv,) or generation.dtype.kind not in 'iu':
        raise ValueError("expected one integer generation per environment")

    def parameter(value, size):
        array = np.asarray(value, dtype=dtype)
        if array.shape not in ((), (size,)) or not np.isfinite(array).all():
            raise ValueError(f"expected a finite scalar or vector of size {size}")
        return array

    def mask(value, default):
        if value is None:
            return default
        bits = np.asarray(value)
        if bits.dtype != np.bool_ or bits.shape not in ((nenv,), observation.shape):
            raise ValueError("expected boolean mask per row or reading")
        return bits[:, None] if bits.ndim == 1 else bits

    enter, exit, dwell = (parameter(value, channels) for value in (enter, exit, dwell))
    dt = parameter(dt, nenv).reshape(-1, 1)
    if np.any(exit >= enter) or np.any(dwell < 0) or np.any(dt < 0):
        raise ValueError("expected exit < enter and nonnegative dwell and dt")
    usable = np.isfinite(observation) & mask(valid, True)
    clear = mask(reset, False)
    if state is None:
        active = np.zeros_like(observation, dtype=bool)
        elapsed = np.zeros_like(observation)
        fired = np.zeros_like(active)
    else:
        if (state.generation.shape != generation.shape or state.generation.dtype.kind not in 'iu'
                or any(field.shape != observation.shape or field.dtype != expected for field, expected in (
                    (state.active, bool), (state.elapsed, dtype), (state.fired, bool)))):
            raise ValueError("incompatible dwell state")
        clear = clear | (generation != state.generation)[:, None]
        active = state.active & ~clear
        elapsed = np.where(clear, 0, state.elapsed)
        fired = state.fired & ~clear

    active = np.where(usable, np.where(active, observation > exit, observation >= enter), active)
    elapsed[~active] = 0
    np.add(elapsed, dt, out=elapsed, where=usable & active)
    pulse = usable & active & ~fired & (elapsed >= dwell)
    fired = active & (fired | pulse)
    return DwellResult(DwellState(generation.copy(), active, elapsed, fired), pulse)
