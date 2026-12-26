"""Implicit load-force feedback for series-elastic rotors on a coupled load."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.actuation.pd.implicit_pd_coupled.reference import _solve


class ElasticForceResult(NamedTuple):
    measured_force: np.ndarray
    unlimited_torque: np.ndarray
    motor_torque: np.ndarray
    saturated: np.ndarray
    rotor_velocity: np.ndarray
    deflection: np.ndarray
    qvel: np.ndarray
    actuator_force: np.ndarray
    load_force: np.ndarray
    qfrc_actuator: np.ndarray
    next_integral: np.ndarray


def step(inertia, qvel, qfrc_applied, rotor_velocity, deflection, axis, gear, rotor_inertia,
         stiffness, damping, target_force, kp, kd, timestep, *, torque_min=-np.inf, torque_max=np.inf,
         integral=0, ki=0, backcalc=0, integral_min=-np.inf, integral_max=np.inf):
    """Advance a backward Euler step with one motor clipping pass.

    inertia is SPD (nenv, nv, nv) float32/64. qvel and qfrc_applied broadcast
    to (nenv, nv), timestep is scalar or (nenv,), axis is (nu,) with repeats
    allowed. Other inputs broadcast to (nenv, nu). Deflection is rotor angle
    minus signed gear times load angle, relative to the spring rest offset.

    measured_force and load_force are individual load-side forces at entry
    and exit; actuator_force is the final rotor-side spring/damper torque.
    With target = target_force / gear, request target + kp*(target - force)
    - kd*rotor_velocity + bias using implicit end values. Zero gains leave
    pure feedforward. The bounded integral bias is in motor torque units;
    ki=0 holds its history without applying it. Feed next_integral back.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if (dtype not in (np.float32, np.float64) or inertia.ndim != 3
            or not np.array_equal(inertia, inertia.swapaxes(1, 2)) or not np.isfinite(inertia).all()
            or _chol.factor(inertia)[1].any()):
        raise ValueError('expected a finite symmetric positive definite inertia batch')
    nenv, nv = inertia.shape[:2]
    axis = np.asarray(axis)
    if axis.ndim != 1 or axis.dtype.kind not in 'iu' or np.any((axis < 0) | (axis >= nv)):
        raise ValueError('expected one valid load axis per rotor')
    dt = np.broadcast_to(np.asarray(timestep, dtype=dtype), (nenv,))[:, None]
    qvel, qfrc_applied = (np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, nv))
                          for value in (qvel, qfrc_applied))
    (rotor_velocity, deflection, gear, rotor_inertia, stiffness, damping, target_force, kp, kd,
     torque_min, torque_max, integral, ki, backcalc, integral_min, integral_max) = (
        np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, axis.size))
        for value in (rotor_velocity, deflection, gear, rotor_inertia, stiffness, damping, target_force,
                      kp, kd, torque_min, torque_max, integral, ki, backcalc, integral_min, integral_max)
    )
    if not all(np.isfinite(value).all() for value in (dt, qvel, qfrc_applied, rotor_velocity, deflection,
                                                      gear, rotor_inertia, target_force, integral)):
        raise ValueError('expected finite states and drive parameters')
    if np.any(dt < 0) or np.any(gear == 0) or np.any(rotor_inertia <= 0):
        raise ValueError('expected nonnegative timestep, nonzero gear and positive rotor inertia')
    if not all(np.all(np.isfinite(value) & (value >= 0)) for value in (stiffness, damping, kp, kd, ki, backcalc)):
        raise ValueError('expected finite nonnegative elastic coefficients and gains')
    if not np.all(torque_min <= torque_max) or not np.all((integral_min <= 0) & (integral_max >= 0)):
        raise ValueError('expected ordered motor limits and integral limits containing zero')

    moment = gear[..., None] * (axis[:, None] == np.arange(nv))
    relative = rotor_velocity - gear * qvel[:, axis]
    spring = stiffness * deflection
    measured = gear * (spring + damping * relative)
    impedance = damping + dt * stiffness

    def response(drive, feedback, drag):
        """Eliminate rotors: force = intercept - slope * moment @ delta_velocity."""
        mobility = dt / (rotor_inertia + dt * drag)
        free = rotor_velocity + mobility * (drive - drag * rotor_velocity)
        denominator = 1 + impedance * mobility * (1 + feedback)
        intercept = (spring + impedance * (free - gear * qvel[:, axis])) / denominator
        slope = impedance / denominator
        effective = inertia + moment.swapaxes(1, 2) @ ((dt * slope)[..., None] * moment)
        rhs = qfrc_applied + (intercept[:, None, :] @ moment)[:, 0]
        delta = _solve(effective, dt * rhs)
        force = intercept - slope * gear * delta[:, axis]
        rotor = free - mobility * (1 + feedback) * force
        return rotor, qvel + delta, force

    target = target_force / gear
    bias = np.where(ki > 0, np.clip(integral, integral_min, integral_max), 0)
    predicted_rotor, _, predicted_force = response((1 + kp) * target + bias, kp, kd)
    request = target + kp * (target - predicted_force) - kd * predicted_rotor + bias
    motor = np.clip(request, torque_min, torque_max)
    rotor, load, force = response(motor, 0, 0)
    stretch = deflection + dt * (rotor - gear * load[:, axis])
    transmitted = (force[:, None, :] @ moment)[:, 0]
    rate = ki * (target - force) + backcalc * (motor - request)
    history = np.where(ki > 0, np.clip(bias + dt * rate, integral_min, integral_max), integral)
    return ElasticForceResult(measured, request, motor, motor != request, rotor, stretch, load,
                              force, gear * force, transmitted, history)
