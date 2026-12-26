"""Reversal-based thermal wear for a batch of actuators."""

from typing import NamedTuple

import numpy as np


class CycleHistory(NamedTuple):
    initialized: np.ndarray
    temperature: np.ndarray
    trend: np.ndarray
    turning_point: np.ndarray
    reversals: np.ndarray
    damage: np.ndarray

    def snapshot(self):
        """Return a writable state view independent of the running history."""
        return CycleHistory(*(field.copy() for field in self))


class ThermalCycleResult(NamedTuple):
    reversal: np.ndarray
    temperature_range: np.ndarray
    increment: np.ndarray
    current_ratio: np.ndarray
    history: CycleHistory


def _interpolate(value, curve, *, capacity=False):
    table = np.asarray(curve, dtype=value.dtype)
    if table.ndim != 2 or table.shape[1] != 2 or len(table) < 2 or not np.isfinite(table).all():
        raise ValueError('expected at least two finite (input, output) pairs')
    knots, levels = table.T
    if knots[0] != 0 or np.any(knots[1:] <= knots[:-1]):
        raise ValueError('curve inputs must increase strictly from zero')
    if capacity:
        if np.any(np.diff(levels) > 0) or levels[0] > 1 or levels[-1] < 0:
            raise ValueError('current ratios must be nonincreasing in [0, 1]')
    elif levels[0] != 0 or np.any(np.diff(levels) < 0):
        raise ValueError('damage must be nondecreasing from zero')
    index = np.searchsorted(knots, value, side='right').clip(1, len(knots) - 1)
    left = index - 1
    fraction = (np.minimum(value, knots[-1]) - knots[left]) / (knots[index] - knots[left])
    result = levels[left] + fraction * (levels[index] - levels[left])
    return np.where(value >= knots[-1], levels[-1], result)


def _previous(previous, shape, dtype):
    types = (np.bool_, dtype, np.int8, dtype, np.int64, dtype)
    if previous is None:
        return CycleHistory(*(np.zeros(shape, kind) for kind in types))
    if not isinstance(previous, CycleHistory) or any(
        field.shape != shape or field.dtype != kind or not np.isfinite(field).all()
        for field, kind in zip(previous, types, strict=True)
    ):
        raise ValueError('expected matching finite CycleHistory arrays')
    if (np.any((previous.trend < -1) | (previous.trend > 1))
            or np.any(previous.reversals < 0) or np.any(previous.damage < 0)):
        raise ValueError('invalid trend, reversal count or damage')
    return previous


def run(temperature, damage_curve, current_curve, previous=None, *, selected=True, enabled=True,
        reset=False, preserve_history=True) -> ThermalCycleResult:
    """Consume one (nenv, nu) float32/64 sample (°C); feed history back as previous.

    First sample or reset seeds the turning point. Equal samples retain trend.
    Each change of direction closes one excursion at the preceding sample;
    only that step reports its range (K) and damage increment. Shared tables
    (range, damage per excursion) and (cumulative damage, current ratio) are
    piecewise linear from input zero and constant beyond their last knot.
    Multiply the nominal current limit by the post-update ratio.

    selected, reset and preserve_history are boolean scalars or (nenv,).
    Reset retains damage and count unless preserve_history is false. Disabled
    (broadcast per slot) or unselected slots ignore samples and resets, keeping
    their history and the ratio implied by their damage. Inputs are not written.
    """
    sample = np.asarray(temperature)
    if sample.ndim != 2 or sample.dtype not in (np.float32, np.float64):
        raise ValueError('expected (nenv, nu) float32 or float64 temperature')
    old = _previous(previous, sample.shape, sample.dtype)

    def mask(value, shape):
        array = np.broadcast_to(value, shape)
        if array.dtype != np.bool_:
            raise ValueError('expected boolean mask')
        return array

    rows = sample.shape[:1]
    active = mask(selected, rows)[:, None] & mask(enabled, sample.shape)
    restart = active & mask(reset, rows)[:, None]
    clear = restart & ~mask(preserve_history, rows)[:, None]
    current = np.where(active, sample, old.temperature)
    if not np.isfinite(current).all():
        raise ValueError('expected finite active temperatures')

    seed = active & (~old.initialized | restart)
    direction = np.where(current > old.temperature, 1, -1).astype(np.int8)
    moving = active & ~seed & (current != old.temperature)
    reversal = moving & (old.trend == -direction)
    trend = np.where(seed, 0, np.where(moving, direction, old.trend))
    point = np.where(seed, current, np.where(reversal, old.temperature, old.turning_point))
    span = np.where(reversal, np.abs(old.temperature - old.turning_point), 0)
    increment = _interpolate(span, damage_curve)
    damage = np.where(clear, 0, np.where(reversal, old.damage + increment, old.damage))
    count = np.where(clear, 0, old.reversals + reversal)
    history = CycleHistory(old.initialized | active, current, trend, point, count, damage)
    return ThermalCycleResult(reversal, span, increment, _interpolate(damage, current_curve, capacity=True), history)
