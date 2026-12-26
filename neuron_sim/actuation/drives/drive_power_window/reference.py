"""Time-weighted mechanical power limits at step boundaries."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.drives.drive_power import reference as drive_power


class WindowState(NamedTuple):
    duration: np.ndarray
    drive: np.ndarray
    regen: np.ndarray
    cursor: np.ndarray


class WindowResult(NamedTuple):
    state: WindowState
    available_energy: np.ndarray
    drive_budget: np.ndarray
    power: drive_power.PowerResult
    drive_energy: np.ndarray
    regen_energy: np.ndarray
    step_regen_energy: np.ndarray


def empty_state(nenv, ngroup, capacity, dtype) -> WindowState:
    """Allocate one independent ring per environment and group."""
    if capacity < 1 or np.dtype(dtype) not in (np.float32, np.float64):
        raise ValueError('expected positive capacity and float32 or float64')
    duration = np.zeros((nenv, ngroup, capacity), dtype)
    return WindowState(duration, np.zeros_like(duration), np.zeros_like(duration), np.zeros((nenv, ngroup), np.intp))


def run(actuator_moment, qvel, candidate_force, group_slots, state, dt, window, energy_limit,
        *, regen_budget=np.inf, enabled=True, reset=False) -> WindowResult:
    """Advance piecewise constant power and return a new state without mutating inputs.

    Use drive_power conventions for channels and slots. Times (s), energy_limit
    (J), regen_budget (W) and boolean reset broadcast to (nenv, ngroup).
    Keep window fixed between resets. Reset clears history before allocation.
    Size the ring for all intervals intersecting the window, including idle
    steps. A zero duration denotes an unused slot; cursor is the next write.

    At step end, only min(dt, window) seconds of the new power count. Positive
    work consumes the limit; regeneration is independently capped and metered,
    not credited against drive. Both energy totals are post-step window integrals;
    step_regen_energy covers the entire step even when longer than the window.
    """
    dtype = np.asarray(qvel).dtype
    shape = (len(qvel), len(group_slots))
    duration, drive, regen, cursor = state
    if (duration.ndim != 3 or duration.shape[:2] != shape or not duration.shape[2]
            or any(value.shape != duration.shape or value.dtype != dtype for value in (duration, drive, regen))):
        raise ValueError('history must match batch, groups and precision')
    capacity = duration.shape[2]
    if (cursor.shape != shape or cursor.dtype.kind not in 'iu'
            or np.any(cursor < 0) or np.any(cursor >= capacity)):
        raise ValueError('invalid history cursor')
    reset = np.broadcast_to(reset, shape)
    if reset.dtype != np.bool_:
        raise ValueError('expected boolean reset')
    dt, window, limit = (np.broadcast_to(np.asarray(value, dtype), shape) for value in (dt, window, energy_limit))
    if not np.all((dt > 0) & np.isfinite(dt) & (window > 0) & np.isfinite(window) & (limit >= 0)):
        raise ValueError('expected finite positive times and nonnegative energy limit')

    write = np.where(reset, 0, cursor.astype(np.intp))
    span = np.minimum(dt, window)
    remaining = np.where(reset, 0, window - span)
    kept = np.zeros_like(duration)
    rows, groups = np.ogrid[:shape[0], :shape[1]]
    for age in range(1, capacity + 1):
        index = rows, groups, (write - age) % capacity
        overlap = np.minimum(duration[index], remaining)
        kept[index] = overlap
        remaining = remaining - overlap
    target = rows, groups, write
    if np.any(kept[target] > 0):
        raise ValueError('capacity too small for live window intervals')

    drive = np.where(kept > 0, drive, 0)
    regen = np.where(kept > 0, regen, 0)
    available = np.maximum(limit - (kept * drive).sum(axis=-1), 0)
    budget = available / span
    power = drive_power.run(actuator_moment, qvel, candidate_force, group_slots, budget, regen_budget, enabled)
    kept[target] = span
    drive[target] = power.drive_used
    regen[target] = power.regen_used
    state = WindowState(kept, drive, regen, (write + 1) % capacity)
    return WindowResult(state, available, budget, power, (kept * drive).sum(axis=-1),
                        (kept * regen).sum(axis=-1), dt * power.regen_used)
