"""One lumped thermal state per actuator, after upstream torque limits."""

from typing import NamedTuple

import numpy as np


class ThermalResult(NamedTuple):
    lower: np.ndarray
    upper: np.ndarray
    actuator_force: np.ndarray
    loss_power: np.ndarray
    heat: np.ndarray
    derated: np.ndarray
    temperature: np.ndarray


def run(temperature, candidate_force, dt, lower, upper, ambient, capacity, conductance,
        loss_coeff, onset, cutoff, *, selected=True, enabled=True, reset=False) -> ThermalResult:
    """Commit torque first, then return temperature for the next call.

    Temperature and candidate_force are matching (nenv, nu) float32 or
    float64 arrays. dt is a nonnegative scalar (s). Finite parameters
    broadcast to that shape in the same precision. All temperatures use °C.
    At step entry scale [lower, upper] (N m, containing zero) by 1 through
    onset, linearly down to 0 at cutoff, then 0. derated means above onset,
    independent of whether the command clips. Hold actuator_force (N m)
    constant over dt, with loss_power (W) = loss_coeff (W/(N m)^2, e.g.
    winding resistance / torque constant squared) times actual torque squared.
    heat (J) is generated energy before cooling. Integrate exactly:
    capacity (J/K) * dT/dt = loss_power - conductance (W/K) * (T - ambient).

    Boolean selected and reset are scalars or (nenv,); enabled broadcasts
    per slot. Unselected or thermally disabled slots bypass this stage:
    pass torque through with unbounded range, hold temperature, no heat or
    derating. Otherwise reset replaces the step with ambient and zero torque
    and bounds. Only advancing slots require finite state and command.
    """
    temperature, candidate = map(np.asarray, (temperature, candidate_force))
    dtype, shape = temperature.dtype, temperature.shape
    if temperature.ndim != 2 or candidate.shape != shape:
        raise ValueError('expected matching (nenv, nu) arrays')
    if dtype not in (np.float32, np.float64) or candidate.dtype != dtype:
        raise ValueError('expected matching float32 or float64 arrays')

    def mask(value, size):
        result = np.broadcast_to(value, size)
        if result.dtype != np.bool_:
            raise ValueError('expected boolean mask')
        return result

    rows = shape[:1]
    active = mask(selected, rows)[:, None] & mask(enabled, shape)
    restart = active & mask(reset, rows)[:, None]
    advance = active & ~restart
    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar dt')

    def parameter(value):
        value = np.asarray(value, dtype=dtype)
        if not np.isfinite(value).all():
            raise ValueError('expected finite thermal parameters')
        return np.broadcast_to(value, shape)

    lower, upper, ambient, capacity, conductance, loss_coeff, onset, cutoff = map(
        parameter, (lower, upper, ambient, capacity, conductance, loss_coeff, onset, cutoff))
    if np.any((lower > 0) | (upper < 0) | (onset >= cutoff)):
        raise ValueError('torque range must contain zero and onset must precede cutoff')
    if np.any((capacity <= 0) | (conductance < 0) | (loss_coeff < 0)):
        raise ValueError('expected positive capacity and nonnegative conductance and loss coefficient')
    start = np.where(advance, temperature, ambient)
    command = np.where(advance, candidate, 0)
    if not np.isfinite(start).all() or not np.isfinite(command).all():
        raise ValueError('expected finite temperature and torque on advancing slots')

    scale = np.clip((cutoff - start) / (cutoff - onset), 0, 1)
    low = np.where(active, np.where(restart, 0, lower * scale), -np.inf)
    high = np.where(active, np.where(restart, 0, upper * scale), np.inf)
    torque = np.clip(command, low, high)
    power = loss_coeff * np.square(torque)
    heat = power * dt
    rate = dt / capacity
    decay = conductance * rate
    gain = np.divide(-np.expm1(-decay), conductance, out=rate, where=decay != 0)
    updated = start + gain * (power - conductance * (start - ambient))
    return ThermalResult(low, high, np.where(active, torque, candidate), power, heat,
                         advance & (start > onset), np.where(advance, updated, np.where(restart, ambient, temperature)))
