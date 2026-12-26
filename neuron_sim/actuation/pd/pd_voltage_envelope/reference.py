"""Voltage-limited implicit PD for coupled, directly driven axes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


class VoltagePDResult(NamedTuple):
    back_emf: np.ndarray
    current_min: np.ndarray
    current_max: np.ndarray
    force_min: np.ndarray
    force_max: np.ndarray
    actuator_force: np.ndarray
    current: np.ndarray
    voltage: np.ndarray
    qacc: np.ndarray
    actuator_velocity: np.ndarray
    electrical_power: np.ndarray
    electrical_work: np.ndarray


def _solve(matrix, rhs):
    lower, failed = _chol.factor(matrix)
    if failed.any():
        raise ValueError('expected positive definite inertia')
    return _chol.solve(lower, rhs)


def step(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         previous, resistance, inductance, torque_constant, voltage_limit, current_limit, rounds=8):
    """Advance one step with fixed targets and a symmetric terminal voltage rail.

    inertia is SPD (nenv, nv, nv) float32/64. timestep is scalar or per
    environment. Other inputs broadcast to (nenv, nv); previous is the last
    returned current. SI torque and back-EMF constants coincide. Freeze EMF
    at initial speed for the exact RL update, then clamp both endpoints to
    the current rating as in motor_current (a hard limiter may force a
    singleton). Zero inductance gives instantaneous equilibrium.

    Start with free implicit feedback, then reclassify both bounds each
    round, refitting all free axes jointly. Commit the last projected force
    with the original inertia. Voltage is the inverse winding command clipped
    to the rails. Signed terminal work uses end current times voltage times
    timestep, positive for draw and negative for return, not shaft work.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if dtype not in (np.float32, np.float64) or inertia.ndim != 3:
        raise ValueError('expected a float32 or float64 inertia batch')
    if not np.isfinite(inertia).all() or not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError('expected finite symmetric inertia')
    if not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError('expected positive integer rounds')
    shape = inertia.shape[:2]
    dt = np.asarray(timestep, dtype=dtype)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (shape[0], 1))

    def axes(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    inputs = tuple(map(axes, (qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied,
                              previous, resistance, inductance, torque_constant, voltage_limit, current_limit)))
    if not all(np.isfinite(value).all() for value in (dt, *inputs)):
        raise ValueError('expected finite inputs')
    (qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied,
     previous, resistance, inductance, torque_constant, voltage_limit, current_limit) = inputs
    if any(np.any(value <= 0) for value in (dt, resistance, torque_constant)):
        raise ValueError('expected positive timestep, resistance and torque constant')
    if any(np.any(value < 0) for value in (kp, kd, inductance, voltage_limit, current_limit)):
        raise ValueError('expected nonnegative gains, inductance and limits')

    back_emf = torque_constant * qvel
    dynamic = inductance > 0
    exponent = -dt * resistance / np.where(dynamic, inductance, 1)
    retained = np.where(dynamic, previous * np.exp(exponent), 0)
    response = np.where(dynamic, -np.expm1(exponent), 1) / resistance

    raw_min = retained + response * (-voltage_limit - back_emf)
    raw_max = retained + response * (voltage_limit - back_emf)
    current_min = np.clip(raw_min, -current_limit, current_limit)
    current_max = np.clip(raw_max, -current_limit, current_limit)
    force_min, force_max = torque_constant * current_min, torque_constant * current_max
    bias = kp * (target_qpos - qpos - dt * qvel) + kd * (target_qvel - qvel)
    feedback = dt * (kd + dt * kp)
    diagonal = np.arange(shape[1])
    free = np.ones(shape, dtype=bool)
    force = np.zeros(shape, dtype=dtype)
    for _ in range(rounds):
        effective = inertia.copy()
        effective[:, diagonal, diagonal] += np.where(free, feedback, 0)
        qacc = _solve(effective, qfrc_applied + np.where(free, bias, force))
        demand = bias - feedback * qacc
        force = np.clip(demand, force_min, force_max)
        free = (demand > force_min) & (demand < force_max)

    qacc = _solve(inertia, qfrc_applied + force)
    velocity = qvel + dt * qacc
    current = np.where(force == force_min, current_min,
                       np.where(force == force_max, current_max, force / torque_constant))
    voltage = np.clip(back_emf + (current - retained) / response, -voltage_limit, voltage_limit)
    voltage = np.where(current <= raw_min, -voltage_limit, np.where(current >= raw_max, voltage_limit, voltage))
    power = voltage * current
    return VoltagePDResult(back_emf, current_min, current_max, force_min, force_max, force,
                           current, voltage, qacc, velocity, power, dt * power)
