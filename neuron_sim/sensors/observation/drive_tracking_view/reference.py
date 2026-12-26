"""Tracking statistics on irregular, independently sampled actuator streams."""

from typing import NamedTuple

import numpy as np


class DriveEvents(NamedTuple):
    drive_id: np.ndarray
    time: np.ndarray
    value: np.ndarray


class CommandStats(NamedTuple):
    time: np.floating
    target: np.floating
    duration: np.floating
    absolute_error: np.floating
    squared_error: np.floating
    overshoot: np.floating
    arrival: np.floating
    direction: np.floating
    band_since: np.floating


class TrackingState(NamedTuple):
    time: np.ndarray
    actual: np.ndarray
    duration: np.ndarray
    absolute_error: np.ndarray
    squared_error: np.ndarray
    overshoot: np.ndarray
    current: np.ndarray
    pending: np.ndarray


class TrackingView(NamedTuple):
    state: TrackingState
    completed: np.ndarray


def _advance(stats, start, end, left, right, totals, band, hold):
    if stats is None:
        return None
    if not np.isfinite(right):
        return stats._replace(band_since=right.dtype.type(np.nan))
    if not np.isfinite(left):
        start, left = end, right

    first, last = left - stats.target, right - stats.target
    dt = end - start
    direction = stats.direction if np.isfinite(stats.direction) else -np.sign(first)
    peak = max(stats.overshoot, direction * first, direction * last)
    area = (abs(first) + abs(last)) / 2
    if first < 0 < last or last < 0 < first:
        area = (first**2 + last**2) / (2 * abs(last - first))
    square = (first**2 + first * last + last**2) / 3
    totals[:3] += (dt, dt * area, dt * square)
    totals[3] = max(totals[3], peak)

    since, arrival = stats.band_since, stats.arrival
    if min(first, last) <= band and max(first, last) >= -band:
        if abs(first) > band:
            since = start + dt * ((np.copysign(band, first) - first) / (last - first))
        elif not np.isfinite(since):
            since = start
        exit_time = end
        if abs(last) > band:
            exit_time = start + dt * ((np.copysign(band, last) - first) / (last - first))
        if not np.isfinite(arrival) and exit_time - since >= hold:
            arrival = since - stats.time
    if abs(last) > band:
        since = end.dtype.type(np.nan)
    return CommandStats(stats.time, stats.target, stats.duration + dt,
                        stats.absolute_error + dt * area, stats.squared_error + dt * square,
                        peak, arrival, direction, since)


def _ordered(events, env, drive):
    ids, times, values = events
    slots = np.flatnonzero(ids[env] == drive)
    for slot in slots[np.argsort(times[env, slots], kind='stable')]:
        yield times[env, slot], values[env, slot]


def drive_tracking_view(commands: DriveEvents, samples: DriveEvents, nu, *, band, hold,
                        state=None, reset=False) -> TrackingView:
    """Accumulate from zero or a previous state, without writing inputs.

    Each stream has (nenv, slots) arrays, independent slot counts, integer
    drive IDs in [0, nu) or -1 padding, and common float32/64 time and value.
    A nonfinite sample breaks interpolation on both sides. Per drive, samples
    must advance strictly across calls; commands may not precede the last
    processed sample. Stable last command wins ties. Boolean reset[nenv]
    drops selected rows before ingestion. Keep scalar band and hold fixed.

    Outputs indexed by (env, drive): state holds the last sample, episode
    duration, integrals of |error| and error², and peak directional overshoot.
    current is CommandStats or None; completed contains the tuple of commands
    superseded this call. pending queues commands beyond the last sample.
    Commands are held constant, actual is linear between valid neighbors.
    Overshoot direction is from first observed actual towards target (zero
    if equal). Arrival is latency to first closed-band entry sustained for
    hold, NaN until confirmed. A rewrite ends the old interval at its limit
    and starts a fresh observation at the same interpolated value.
    """
    if not isinstance(nu, (int, np.integer)) or nu < 0:
        raise ValueError('expected nonnegative actuator count')
    dtype = samples.value.dtype
    if samples.value.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32/64 sample matrix')
    shape = (samples.value.shape[0], nu)
    for ids, times, values in (commands, samples):
        if ids.ndim != 2 or ids.shape[0] != shape[0] or ids.shape != times.shape or ids.shape != values.shape:
            raise ValueError('inconsistent event shapes')
        if ids.dtype.kind not in 'iu' or np.any((ids < -1) | (ids >= nu)):
            raise ValueError('invalid drive ID')
        if times.dtype != dtype or values.dtype != dtype or not np.isfinite(times[ids >= 0]).all():
            raise ValueError('invalid precision or timestamp')
    if not np.isfinite(commands.value[commands.drive_id >= 0]).all():
        raise ValueError('nonfinite target')
    params = np.asarray([band, hold], dtype=dtype)
    if params.shape != (2,) or not np.isfinite(params).all() or np.any(params < 0):
        raise ValueError('expected finite nonnegative band and hold')
    reset = np.broadcast_to(reset, shape[:1])
    if reset.dtype != np.bool_:
        raise ValueError('expected boolean reset')
    if state is not None and (state.time.dtype != dtype or any(field.shape != shape for field in state)):
        raise ValueError('incompatible tracking state')

    zero, missing = dtype.type(0), dtype.type(np.nan)
    totals = np.zeros((*shape, 4), dtype)
    result = TrackingState(np.empty(shape, dtype), np.empty(shape, dtype),
                           *np.moveaxis(totals, -1, 0), np.empty(shape, object), np.empty(shape, object))
    completed = np.empty(shape, object)
    for index in np.ndindex(shape):
        env, drive = index
        time = actual = missing
        current = None
        queue = []
        if state is not None and not reset[env]:
            time, actual = state.time[index], state.actual[index]
            current = state.current[index]
            queue.extend(state.pending[index])
            totals[index] = (state.duration[index], state.absolute_error[index],
                             state.squared_error[index], state.overshoot[index])

        queue.extend(_ordered(commands, env, drive))
        pending = sorted(dict(queue).items())
        if pending and pending[0][0] < time:
            raise ValueError('command behind processed sample')
        closed = []
        cursor = 0
        if pending and pending[0][0] == time:
            if current is not None and current.time < time:
                closed.append(current)
            current = CommandStats(time, pending[0][1], zero, zero, zero, zero, missing, missing, missing)
            current = _advance(current, time, time, actual, actual, totals[index], *params)
            cursor = 1
        for end, right in _ordered(samples, env, drive):
            if end <= time:
                raise ValueError('samples must advance strictly')
            start, left = time, actual
            while cursor < len(pending) and pending[cursor][0] <= end:
                when, target = pending[cursor]
                cursor += 1
                value = missing
                if when == end:
                    value = right
                elif np.isfinite(actual) and np.isfinite(right):
                    value = actual + (right - actual) * ((when - time) / (end - time))
                if current is not None:
                    closed.append(_advance(current, start, when, left, value, totals[index], *params))
                current = CommandStats(when, target, zero, zero, zero, zero, missing, missing, missing)
                start, left = when, value
            current = _advance(current, start, end, left, right, totals[index], *params)
            time, actual = end, right

        result.time[index], result.actual[index] = time, actual
        result.current[index], result.pending[index] = current, tuple(pending[cursor:])
        completed[index] = tuple(closed)
    return TrackingView(result, completed)
