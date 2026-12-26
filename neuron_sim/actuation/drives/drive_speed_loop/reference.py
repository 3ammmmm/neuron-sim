"""Sampled speed PI and a continuously stepped DC motor winding."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.drives.motor_current import reference as motor_current


class State(NamedTuple):
    remaining: np.ndarray
    integral: np.ndarray
    unlimited_current: np.ndarray
    current_request: np.ndarray
    current: np.ndarray


class Result(NamedTuple):
    state: State
    sampled: np.ndarray
    actuator_velocity: np.ndarray
    voltage: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray


def step(actuator_moment, qvel, target_velocity, timestep, *, period, kp, ki, backcalc,
         integral_limit, speed_limit, resistance, inductance, torque_constant, voltage_limit,
         current_limit, state=None, enabled=True):
    """Advance one electrical frame. Pass result.state back on the next call.

    Moment (nenv, nu, nv), qvel (nenv, nv), shaft targets and floating state
    (nenv, nu) share float32/64. Model parameters are scalar or (nu,).
    Integer period in frames and boolean enabled broadcast over (nenv, nu).
    Keep period and timestep fixed. Disabled slots open and clear all state;
    the first enabled frame samples immediately.

    PI outputs amps using the incoming integral. Motoring capacity falls
    linearly to zero at speed_limit; braking retains rated current. Project
    onto the supply's steady current range, then enforce rated amps even
    under forced regeneration. Hold both raw and limited requests between
    samples, not voltage: compensate live back-EMF each frame. On samples
    integrate ki*speed_error + backcalc*(end_current - raw) over a period.
    Zero ki ignores and freezes the integral. Actual torque uses end current.
    """
    nenv, nu, nv = actuator_moment.shape
    shape = (nenv, nu)
    dtype = qvel.dtype
    if dtype not in (np.float32, np.float64) or qvel.shape != (nenv, nv):
        raise ValueError('expected a float32 or float64 velocity batch')
    if actuator_moment.dtype != dtype or target_velocity.dtype != dtype or target_velocity.shape != shape:
        raise ValueError('expected matching moment and shaft targets')
    if not np.isfinite(target_velocity).all():
        raise ValueError('expected finite speed targets')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite timestep')
    period = np.broadcast_to(period, shape)
    enabled = np.broadcast_to(enabled, shape)
    if (enabled.dtype != np.bool_ or period.dtype.kind not in 'iu' or np.any(period < 1)
            or np.any(period > np.iinfo(np.int64).max)):
        raise ValueError('expected boolean enabled and positive integer period')
    period = period.astype(np.int64, copy=False)
    params = (kp, ki, backcalc, integral_limit, speed_limit, resistance, inductance,
              torque_constant, voltage_limit, current_limit)
    params = tuple(np.broadcast_to(np.asarray(value, dtype=dtype), (nu,)) for value in params)
    if any(not np.isfinite(value).all() or np.any(value < 0) for value in params):
        raise ValueError('expected finite nonnegative model parameters')
    (kp, ki, backcalc, integral_limit, speed_limit, resistance, inductance,
     torque_constant, voltage_limit, current_limit) = params
    if np.any(speed_limit == 0) or np.any(resistance == 0):
        raise ValueError('expected positive speed limits and resistance')

    if state is None:
        state = State(np.zeros(shape, np.int64), *(np.zeros(shape, dtype) for _ in range(4)))
    if (state.remaining.shape != shape or state.remaining.dtype != np.int64
            or np.any(state.remaining < 0) or np.any(state.remaining >= period)):
        raise ValueError('invalid sampling countdown')
    if any(value.shape != shape or value.dtype != dtype or not np.isfinite(value).all() for value in state[1:]):
        raise ValueError('invalid speed loop history')

    sampled = enabled & (state.remaining == 0)
    remaining = np.where(enabled, np.where(sampled, period, state.remaining) - 1, 0)
    moment = np.where(enabled[..., None], actuator_moment, 0)
    velocity = (moment @ qvel[..., None])[..., 0]
    error = np.where(sampled, target_velocity - velocity, 0)
    bias = np.clip(state.integral, -integral_limit, integral_limit)
    command = kp * error + np.where(ki > 0, bias, 0)
    raw = np.where(sampled, command, np.where(enabled, state.unlimited_current, 0))
    capacity = current_limit * np.clip(1 - np.abs(velocity) / speed_limit, 0, 1)
    limit = np.where(raw * velocity > 0, capacity, current_limit)
    emf = torque_constant * velocity
    bounded = np.clip(raw, -limit, limit)
    feasible = np.clip(bounded, (-voltage_limit - emf) / resistance, (voltage_limit - emf) / resistance)
    request = np.where(sampled, np.clip(feasible, -current_limit, current_limit),
                       np.where(enabled, state.current_request, 0))

    motor = motor_current.run(moment, qvel, resistance * request + emf, np.where(enabled, state.current, 0),
                              dt, resistance, inductance, torque_constant, voltage_limit, current_limit)
    rate = ki * error + backcalc * (motor.current - raw)
    updated = np.clip(bias + dt * period.astype(dtype) * rate, -integral_limit, integral_limit)
    integral = np.where(enabled, np.where(sampled & (ki > 0), updated, state.integral), 0)
    history = State(remaining, integral, raw, request, motor.history)
    return Result(history, sampled, velocity, motor.voltage, motor.actuator_force, motor.qfrc_actuator)
