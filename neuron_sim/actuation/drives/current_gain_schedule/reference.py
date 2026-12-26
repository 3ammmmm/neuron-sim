"""Batched gain-scheduled PI control of independent DC motor windings."""

from typing import NamedTuple

import numpy as np


class CurrentHistory(NamedTuple):
    current: np.ndarray
    bias: np.ndarray
    kp: np.ndarray


class CurrentScheduleResult(NamedTuple):
    kp: np.ndarray
    ki: np.ndarray
    requested_voltage: np.ndarray
    voltage: np.ndarray
    current: np.ndarray
    actuator_force: np.ndarray
    saturated: np.ndarray
    disabled: np.ndarray
    history: CurrentHistory


def _cell(axis, value):
    if axis.ndim != 1 or axis.size < 2 or not np.all(axis[1:] > axis[:-1]):
        raise ValueError('expected at least two strictly increasing knots')
    point = np.clip(value, axis[0], axis[-1])
    index = np.clip(np.searchsorted(axis, point) - 1, 0, axis.size - 2)
    return index, (point - axis[index]) / (axis[index + 1] - axis[index])


def run(target, actuator_velocity, temperature, previous, timestep, *, speed_grid, temperature_grid,
        kp_table, ki_table, resistance, inductance, torque_constant, voltage_limit,
        selected=True, enabled=True) -> CurrentScheduleResult:
    """Advance one frame; pass history as previous, or None for a cold start.

    Data and history are matching (nenv, nu) float32 or float64 arrays.
    Shared tables index absolute speed (rad/s) then temperature (C), with
    constant extension at edges. Motor parameters are scalar or (nu,) in SI.
    History stores winding amps, integral volts and last active kp (-1 if
    never active). Transfer bias at the present error to preserve PI voltage,
    then integrate for the next step unless that would deepen saturation.
    Hold signed speed and applied volts constant over timestep (s); L=0
    gives immediate equilibrium. Torque and back-EMF constants coincide.

    selected broadcasts to (nenv,), enabled to (nenv, nu). Inactive slots
    hold history and emit zero numeric outputs. Only selected, switched-off
    slots report disabled; equality at the voltage limit is not saturation.
    """
    target = np.asarray(target)
    shape, dtype = target.shape, target.dtype
    if target.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected (nenv, nu) float32 or float64 target')
    rows = np.broadcast_to(selected, shape[:1])[:, None]
    enabled = np.broadcast_to(enabled, shape)
    if rows.dtype != np.bool_ or enabled.dtype != np.bool_:
        raise ValueError('expected boolean masks')
    active = rows & enabled
    if previous is None:
        previous = CurrentHistory(np.zeros_like(target), np.zeros_like(target), np.full_like(target, -1))

    def data(value):
        value = np.asarray(value)
        if value.shape != shape or value.dtype != dtype or not np.isfinite(value[active]).all():
            raise ValueError('expected matching data with finite active slots')
        return np.where(active, value, 0)

    command, velocity, heat = map(data, (target, actuator_velocity, temperature))
    current, bias, old_kp = map(data, previous)
    if np.any((old_kp < 0) & (old_kp != -1)):
        raise ValueError('invalid previous kp')

    def parameter(value):
        value = np.asarray(value, dtype=dtype)
        if not np.isfinite(value).all():
            raise ValueError('expected finite model parameters')
        return value

    dt = parameter(timestep)
    resistance, inductance, constant, limit = (
        np.broadcast_to(parameter(value), shape[1:])
        for value in (resistance, inductance, torque_constant, voltage_limit))
    if dt.ndim or dt < 0 or np.any(resistance <= 0) or np.any(inductance < 0) or np.any(limit < 0):
        raise ValueError('expected R > 0 and nonnegative scalar dt, inductance and voltage limit')
    speeds, temperatures = map(parameter, (speed_grid, temperature_grid))
    speed_index, speed_weight = _cell(speeds, np.abs(velocity))
    temp_index, temp_weight = _cell(temperatures, heat)
    if speeds[0] < 0:
        raise ValueError('expected nonnegative speed knots')

    def interpolate(table):
        table = parameter(table)
        if table.shape != (speeds.size, temperatures.size) or np.any(table < 0):
            raise ValueError('expected nonnegative gains indexed by speed and temperature')

        def at_speed(index):
            return ((1 - temp_weight) * table[index, temp_index]
                    + temp_weight * table[index, temp_index + 1])

        return (1 - speed_weight) * at_speed(speed_index) + speed_weight * at_speed(speed_index + 1)

    kp, ki = map(interpolate, (kp_table, ki_table))
    error = command - current
    transferred = bias + np.where(old_kp == -1, 0, old_kp - kp) * error
    requested = kp * error + transferred
    voltage = np.clip(requested, -limit, limit)
    blocked = ((requested > limit) & (error > 0)) | ((requested < -limit) & (error < 0))
    next_bias = transferred + np.where(blocked, 0, dt * ki * error)
    equilibrium = (voltage - constant * velocity) / resistance
    dynamic = inductance > 0
    exponent = -dt * resistance / np.where(dynamic, inductance, 1)
    amps = np.where(dynamic, current * np.exp(exponent) - equilibrium * np.expm1(exponent), equilibrium)
    history = CurrentHistory(*(np.where(active, new, old)
                               for new, old in zip((amps, next_bias, kp), previous, strict=True)))
    outputs = (kp, ki, requested, voltage, amps, constant * amps)
    return CurrentScheduleResult(*(np.where(active, value, 0) for value in outputs),
                                 active & (requested != voltage), rows & ~enabled, history)
