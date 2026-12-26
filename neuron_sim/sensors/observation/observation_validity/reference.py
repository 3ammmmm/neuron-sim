"""Compose a batched observation from timestamped, independently arriving channels."""

from typing import NamedTuple

import numpy as np

SAMPLE, HELD, DEFAULT, INVALID = 1, 2, 4, 8
NEVER, EXPIRED = 16, 32


class SampleHistory(NamedTuple):
    sample: np.ndarray
    timestamp: np.ndarray
    valid: np.ndarray
    time: np.ndarray


class ValidityResult(NamedTuple):
    observation: np.ndarray
    age: np.ndarray
    source: np.ndarray
    valid: np.ndarray
    history: SampleHistory


def observation_validity(
    sample, timestamp, valid, time, widths, max_age, mode, default, history=None, *, reset_ids=(), terminated=None
) -> ValidityResult:
    """Commit one frame without modifying inputs. Start with history=None.

    sample (E, sum(widths)) and default (sum(widths),) concatenate channel
    components in order. timestamp and boolean arrival validity are (E, C),
    time and boolean terminated are (E,), and max_age and mode are (C,).
    All real arrays share precision. Reset or clock rollback clears a row
    before arrivals; termination clears it after producing its final view.

    Finite, nonfuture samples replace older or equal timestamps atomically.
    History validity denotes a stored sample, even after expiry. Age is +inf
    if never sampled. Only in-window arrivals (SAMPLE) and in-window history
    in 'hold' mode (HELD) are valid. Otherwise 'default' emits DEFAULT and
    the other modes ('invalid', 'hold') emit zero (INVALID). Source also
    carries NEVER or EXPIRED when applicable. Fills never enter history.
    """
    if sample.ndim != 2 or sample.dtype not in (np.float32, np.float64):
        raise ValueError("sample must be a float32 or float64 matrix")
    nenv, size = sample.shape
    widths = np.asarray(widths)
    if widths.ndim != 1 or widths.dtype.kind not in 'iu' or np.any(widths <= 0) or sum(map(int, widths)) != size:
        raise ValueError("positive channel widths must sum to the sample width")
    channels = (widths.size,)
    batch = (nenv,)
    grid = batch + channels
    mode = np.asarray(mode)
    if mode.shape != channels or not np.isin(mode, ('hold', 'default', 'invalid')).all():
        raise ValueError("expected one hold/default/invalid mode per channel")

    def check(array, shape, dtype=sample.dtype):
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f"expected shape {shape} and dtype {dtype}")

    check(timestamp, grid)
    check(valid, grid, np.bool_)
    check(time, batch)
    check(default, (size,))
    check(max_age, channels)
    if not (np.isfinite(time).all() and np.isfinite(default).all() and np.all(max_age >= 0)):
        raise ValueError("time and default must be finite and max_age nonnegative")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError("reset_ids must be an integer sequence")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("reset_ids outside batch")
    if terminated is None:
        terminated = np.zeros(batch, bool)
    check(terminated, batch, np.bool_)

    if history is None:
        values = np.zeros_like(sample)
        stamps = np.zeros_like(timestamp)
        seen = np.zeros_like(valid)
    else:
        check(history.sample, sample.shape)
        check(history.timestamp, grid)
        check(history.valid, grid, np.bool_)
        check(history.time, batch)
        values = history.sample.copy()
        stamps = history.timestamp.copy()
        seen = history.valid.copy()
        seen[time < history.time] = False
        seen[ids.astype(np.intp)] = False

    widths = widths.astype(np.intp)
    starts = np.cumsum(widths) - widths
    seen &= np.isfinite(stamps) & (stamps <= time[:, None])
    seen &= np.logical_and.reduceat(np.isfinite(values), starts, axis=1)
    accept = valid & np.isfinite(timestamp) & (timestamp <= time[:, None])
    accept &= np.logical_and.reduceat(np.isfinite(sample), starts, axis=1)
    accept &= ~seen | (timestamp >= stamps)
    np.copyto(values, sample, where=np.repeat(accept, widths, axis=1))
    stamps[accept] = timestamp[accept]
    seen |= accept

    age = np.full_like(stamps, np.inf)
    np.subtract(time[:, None], stamps, out=age, where=seen)
    expired = seen & (age > max_age)
    usable = seen & ~expired & (accept | (mode == 'hold'))
    source = np.where(usable, np.where(accept, SAMPLE, HELD), np.where(mode == 'default', DEFAULT, INVALID))
    source = source.astype(np.uint8)
    source[~seen] |= NEVER
    source[expired] |= EXPIRED
    fill = np.where(np.repeat(mode == 'default', widths), default, 0)
    observation = np.where(np.repeat(usable, widths, axis=1), values, fill)

    seen[terminated] = False
    stamps[~seen] = 0
    values[np.repeat(~seen, widths, axis=1)] = 0
    return ValidityResult(observation, age, source, usable, SampleHistory(values, stamps, seen, time.copy()))
