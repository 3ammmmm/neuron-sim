"""Batched device clocks with piecewise constant oscillator and sample rates."""

from typing import NamedTuple

import numpy as np


class SensorClockState(NamedTuple):
    local_time: np.ndarray
    rate: np.ndarray
    phase: np.ndarray
    sequence: np.ndarray
    last_local: np.ndarray
    last_sim: np.ndarray


class SensorClockResult(NamedTuple):
    count: np.ndarray
    sequence: np.ndarray
    last_local: np.ndarray
    last_sim: np.ndarray
    state: SensorClockState


def _mask(value, shape):
    if value is None:
        return np.ones(shape, bool)
    value = np.asarray(value)
    if value.dtype != np.bool_ or value.shape != shape:
        raise ValueError('expected a boolean mask per environment and clock group')
    return value


def sensor_clock_randomization(sim_time, dt, frequency, groups, *, state=None, samples=None,
                               bounds=0, reset=None, selected=None, rate=None):
    """Advance selected clocks on (sim_time, sim_time + dt], in seconds.

    sim_time and dt are scalars or (E,) vectors. State and masks are (E,G);
    groups[D] maps devices to clocks for the four (E,D) result arrays.
    Initially all clocks reset. Later only selected reset bits redraw from
    samples[E,G,2] in [0,1], using bounds broadcast to (G,2,2): low/high
    for offset in seconds and fractional frequency error, respectively.
    Reset starts at sim_time + offset on the local sampling grid; sequence
    counts subsequent ticks, with zero and NaN timestamps until the first.

    frequency (Hz per local second) and optional rate (local seconds per
    simulation second, overriding even a reset) broadcast to (E,G). Changes
    at the left endpoint preserve local time and fractional cycle progress.
    Unselected clocks freeze, including their last sample and oscillator.
    """
    if samples is not None:
        samples = np.asarray(samples)
        if samples.ndim != 3 or samples.shape[2] != 2 or samples.dtype not in (np.float32, np.float64):
            raise ValueError('expected float32 or float64 samples (E,G,2)')
    initializing = state is None
    if initializing:
        if samples is None:
            raise ValueError('initialization requires samples')
        shape, dtype = samples.shape[:2], samples.dtype
        local = np.empty(shape, dtype)
        speed, phase = np.empty_like(local), np.empty_like(local)
        sequence = np.empty(shape, np.int64)
        last_local, last_sim = np.empty_like(local), np.empty_like(local)
    else:
        shape, dtype = state.local_time.shape, state.local_time.dtype
        if len(shape) != 2 or dtype not in (np.float32, np.float64) or any(
            field.shape != shape or field.dtype != (np.int64 if name == 'sequence' else dtype)
            for name, field in state._asdict().items()
        ):
            raise ValueError('incompatible clock state')
        local, speed, phase, sequence, last_local, last_sim = (field.copy() for field in state)
    active = _mask(selected, shape)
    redraw = np.full(shape, initializing, bool)
    if reset is not None:
        redraw |= active & _mask(reset, shape)
    start, duration = (np.broadcast_to(np.asarray(value, dtype), (shape[0],))[:, None] for value in (sim_time, dt))
    hz = np.broadcast_to(np.asarray(frequency, dtype), shape)
    if not np.isfinite(start).all() or not np.isfinite(duration).all() or np.any(duration < 0):
        raise ValueError('expected finite time and nonnegative duration')
    if not np.all(np.isfinite(hz) & (hz > 0)):
        raise ValueError('expected positive finite sampling frequency')
    groups = np.asarray(groups)
    if groups.ndim != 1 or groups.dtype.kind not in 'iu' or np.any(groups < 0) or np.any(groups >= shape[1]):
        raise ValueError('expected one valid clock group per device')

    if np.any(redraw):
        if samples is None or samples.shape != (*shape, 2) or samples.dtype != dtype:
            raise ValueError('reset requires matching samples')
        unit = samples[redraw]
        if not np.all((unit >= 0) & (unit <= 1)):
            raise ValueError('expected reset samples in [0,1]')
        limits = np.broadcast_to(np.asarray(bounds, dtype), (shape[1], 2, 2))
        low, high = limits[..., 0], limits[..., 1]
        if not np.isfinite(limits).all() or np.any(low > high) or np.any(low[:, 1] <= -1):
            raise ValueError('expected ordered finite bounds and frequency error above -1')
        columns = np.nonzero(redraw)[1]
        low, high = low[columns], high[columns]
        offset, error = np.where(unit == 1, high, low + unit * (high - low)).T
        local[redraw] = np.broadcast_to(start, shape)[redraw] + offset
        speed[redraw] = 1 + error
        fraction = (local[redraw] * hz[redraw]) % 1
        phase[redraw] = np.where(fraction == 1, 0, fraction)
        sequence[redraw] = 0
        last_local[redraw] = last_sim[redraw] = np.nan

    if rate is not None:
        speed[active] = np.broadcast_to(np.asarray(rate, dtype), shape)[active]
        if not np.all(np.isfinite(speed) & (speed > 0)):
            raise ValueError('expected positive finite clock rate')
    elapsed = np.where(active, duration * speed, 0)
    local[active] += elapsed[active]
    cycles = phase + elapsed * hz
    whole = np.floor(cycles)
    if np.any(whole >= 2**63):
        raise OverflowError('sample count outside int64')
    count = whole.astype(np.int64)
    if np.any(sequence > np.iinfo(np.int64).max - count):
        raise OverflowError('sample sequence outside int64')
    sequence += count
    phase[active] = (cycles - whole)[active]
    due = count > 0
    age = phase[due] / hz[due]
    last_local[due] = local[due] - age
    last_sim[due] = np.broadcast_to(start + duration, shape)[due] - age / speed[due]
    updated = SensorClockState(local, speed, phase, sequence, last_local, last_sim)
    return SensorClockResult(count[:, groups], sequence[:, groups], last_local[:, groups], last_sim[:, groups], updated)
