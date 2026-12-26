"""Sampled PI current control with back-EMF compensation and voltage tracking."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.drives.motor_current import reference as motor_current


class CurrentLoopResult(NamedTuple):
    unlimited_voltage: np.ndarray
    voltage: np.ndarray
    saturated: np.ndarray
    current: np.ndarray
    next_integral: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray


def run(actuator_moment, qvel, target_current, current, integral, timestep, resistance, inductance,
        torque_constant, voltage_limit, current_limit, bus_voltage, kp, ki, backcalc,
        enabled=True) -> CurrentLoopResult:
    """Return one step; feed current and next_integral back as current and integral.

    Transmission, scalar dt and (nu,) motor parameters follow motor_current.
    Target and both histories are (nenv, nu) in qvel precision. Gains, bus
    magnitude and boolean enabled broadcast to that shape (use (nenv, 1)
    for a shared bus per environment). Both PI terms sample start current.
    The integral is volts; backcalc (1/s) tracks terminal minus requested
    voltage after both symmetric limits. Zero ki ignores and holds the bias.
    Disabled motors hold both histories but deliver no voltage or torque.
    """
    nenv, nu, nv = actuator_moment.shape
    shape = (nenv, nu)
    dtype = qvel.dtype
    if qvel.shape != (nenv, nv) or dtype not in (np.float32, np.float64):
        raise ValueError('expected a float32 or float64 velocity batch')
    if any(state.shape != shape or state.dtype != dtype for state in (target_current, current, integral)):
        raise ValueError('expected (nenv, nu) current and integral arrays in qvel precision')
    enabled = np.broadcast_to(enabled, shape)
    if enabled.dtype != np.bool_:
        raise ValueError('expected boolean enabled')
    kp, ki, backcalc, bus_voltage = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape) for value in (kp, ki, backcalc, bus_voltage)
    )
    if not all(np.all(np.isfinite(value) & (value >= 0)) for value in (kp, ki, backcalc, bus_voltage)):
        raise ValueError('expected finite nonnegative gains and bus voltage')

    moment = np.where(enabled[..., None], actuator_moment, 0)
    previous = np.where(enabled, current, 0)
    error = np.where(enabled, target_current, 0) - previous
    advance = enabled & (ki > 0)
    bias = np.where(advance, integral, 0)
    velocity = (moment @ qvel[..., None])[..., 0]
    unlimited = torque_constant * velocity + kp * error + bias
    if not np.isfinite(unlimited).all():
        raise ValueError('nonfinite voltage request')
    command = np.clip(unlimited, -bus_voltage, bus_voltage)
    motor = motor_current.run(moment, qvel, command, previous, timestep, resistance, inductance,
                              torque_constant, voltage_limit, current_limit)
    residual = motor.voltage - unlimited
    updated = bias + np.asarray(timestep, dtype=dtype) * (ki * error + backcalc * residual)
    return CurrentLoopResult(unlimited, motor.voltage, residual != 0, np.where(enabled, motor.current, current),
                             np.where(advance, updated, integral), motor.actuator_force, motor.qfrc_actuator)
