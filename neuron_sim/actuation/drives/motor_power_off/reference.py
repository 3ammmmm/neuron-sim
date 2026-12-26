"""DC winding response with an isolated open circuit or a shorting brake."""

from typing import NamedTuple

import numpy as np

OPEN = 0
SHORT = 1


class MotorPowerOffResult(NamedTuple):
    actuator_velocity: np.ndarray
    current: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    mechanical_work: np.ndarray
    copper_loss: np.ndarray
    supplied_energy: np.ndarray
    returned_energy: np.ndarray
    history: np.ndarray


def _moments(start, end, steady, decay):
    """Mean and variance of current on a conducting interval, decay = R t / L.

    For endpoint difference d, variance is d² f and mean is the endpoint
    average plus d * decay * f, where f = (coth(decay/2)/2 - 1/decay)/decay.
    Use its regular series near zero and the integrated exponential elsewhere.
    """
    small = decay < 0.25
    square = np.where(small, decay, 0)**2
    series = 1 / 12 - square * (1 / 720 - square * (1 / 30240 - square * (1 / 1209600 - square / 47900160)))
    scale = np.where(small, 1, decay)
    rise = -np.expm1(-scale)
    factor = np.where(small, series, (1 / rise - 0.5 - 1 / scale) / scale)
    change = end - start
    mean = np.where(small, (start + end) * 0.5 + change * decay * factor,
                    start * (rise / scale) + steady * (1 - rise / scale))
    return mean, change**2 * factor


def run(actuator_moment, qvel, voltage, previous, timestep, resistance, inductance,
        torque_constant, bus_voltage, enabled, terminal_mode) -> MotorPowerOffResult:
    """Advance L di/dt = V - k omega - R i at constant speed (SI).

    Moment (env, motor, dof), qvel (env, dof), command voltage and previous
    current (env, motor) share float32 or float64. Circuit parameters are
    scalar or per motor. Boolean enabled and integer terminal_mode broadcast
    over currents. Enabled commands clip to ±bus_voltage. Disabled SHORT
    connects zero volts. Disabled OPEN routes existing current through an
    ideal one-way bus clamp at -sign(i0) * bus_voltage until first zero,
    then isolates both terminals (no new conduction even at overspeed).

    Zero L gives instantaneous equilibrium, or zero for OPEN. Pass history
    as previous. Force is full-step mean torque (instantaneous at dt=0).
    All energy fields including copper_loss are per-step joules; gross
    supply draw and return are separate even if driven current reverses.
    """
    moment, speed, command, start = map(np.asarray, (actuator_moment, qvel, voltage, previous))
    dtype = speed.dtype
    nenv, nu, nv = moment.shape
    shape = (nenv, nu)
    if speed.shape != (nenv, nv) or command.shape != shape or start.shape != shape:
        raise ValueError('inconsistent motor shapes')
    if dtype not in (np.float32, np.float64) or any(arr.dtype != dtype for arr in (moment, command, start)):
        raise ValueError('expected matching float32 or float64 arrays')
    enabled = np.broadcast_to(enabled, shape)
    mode = np.broadcast_to(terminal_mode, shape)
    if enabled.dtype != np.bool_ or mode.dtype.kind not in 'iu' or np.any((mode != OPEN) & (mode != SHORT)):
        raise ValueError('expected boolean enabled and OPEN or SHORT mode')
    command = np.where(enabled, command, 0)
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar timestep')
    resistance, inductance, torque_constant, bus = (
        np.broadcast_to(np.asarray(value, dtype=dtype), (nu,))
        for value in (resistance, inductance, torque_constant, bus_voltage))
    fields = moment, speed, command, start, resistance, inductance, torque_constant, bus
    if not all(np.isfinite(field).all() for field in fields):
        raise ValueError('expected finite circuit inputs')
    if np.any((resistance <= 0) | (inductance < 0) | (bus < 0)):
        raise ValueError('expected R > 0, L >= 0 and bus voltage >= 0')

    velocity = (moment @ speed[..., None])[..., 0]
    opened = ~enabled & (mode == OPEN)
    applied = np.where(opened, -np.sign(start) * bus, np.clip(command, -bus, bus))
    steady = (applied - torque_constant * velocity) / resistance
    dynamic = inductance > 0
    tau = np.where(dynamic, inductance / resistance, 1)
    crossing = dynamic & (np.sign(start) * steady < 0)
    ratio = np.divide(-start, steady, out=np.zeros_like(start), where=crossing)
    zero_time = tau * np.log1p(ratio)
    reaches_zero = crossing & (zero_time <= dt)
    isolated = opened & ((start == 0) | ~dynamic)
    duration = np.where(isolated, 0, np.where(opened & reaches_zero, zero_time, dt))
    decay = duration / tau
    initial = np.where(dynamic, start, steady)
    end = initial * np.exp(-decay) - steady * np.expm1(-decay)
    end = np.where(dynamic, end, steady)
    end = np.where(isolated | (opened & (reaches_zero | (np.sign(start) * end < 0))), 0, end)
    mean, variance = _moments(initial, end, steady, decay)
    charge = mean * duration
    loss = resistance * duration * (mean**2 + variance)
    force = torque_constant * (charge / dt if dt else end)
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]

    first = np.zeros_like(start)
    if np.any(enabled & reaches_zero):
        prefix = np.where(enabled & reaches_zero, zero_time, 0)
        before, _ = _moments(start, 0, steady, prefix / tau)
        first = applied * (before * prefix)
    last = applied * charge - first
    supplied = np.maximum(first, 0) + np.maximum(last, 0)
    returned = np.maximum(-first, 0) + np.maximum(-last, 0)
    return MotorPowerOffResult(velocity, end, force, load, torque_constant * velocity * charge,
                               loss, supplied, returned, end.copy())
