"""One-way, torque-limited coupling of independent rotor/load pairs."""

from typing import NamedTuple

import numpy as np


class OverrunningResult(NamedTuple):
    rotor_velocity: np.ndarray
    qvel: np.ndarray
    engaged: np.ndarray
    impulse: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    history: np.ndarray


def step(rotor_velocity, qvel, motor_torque, qfrc_applied, load_invweight, previous,
         timestep, gear, rotor_inertia, direction, torque_limit, *, enabled=True, reset=False) -> OverrunningResult:
    """Advance (nenv, nu) pairs in their common precision without mutating inputs.

    The (nu,) gear maps load velocity to rotor coordinates. Direction (+1 or
    -1) selects the allowed sign of transmitted rotor impulse, independently
    of gear sign. Rotor inertia and torque capacity are also (nu,). Zero
    inverse load inertia prescribes load velocity.

    External torques act even when the coupling is disabled. Catch-up at
    free end velocities engages, including torque-limited slip; overrun,
    disabled slots and zero capacity release. At equal speeds only, retain
    previous engagement unless reset. Pass history as previous next step.
    Enabled broadcasts to (nenv, nu); reset is scalar or per environment.
    """
    dtype = qvel.dtype
    if qvel.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected (nenv, nu) float32 or float64 velocities')
    nenv, nu = qvel.shape
    for field in (rotor_velocity, qvel, motor_torque, qfrc_applied, load_invweight):
        if field.shape != qvel.shape or field.dtype != dtype or not np.isfinite(field).all():
            raise ValueError('expected finite data matching qvel')
    for param in (gear, rotor_inertia, torque_limit):
        if param.shape != (nu,) or param.dtype != dtype or not np.isfinite(param).all():
            raise ValueError('expected finite (nu,) parameters in qvel precision')
    if np.any(gear == 0) or np.any(rotor_inertia <= 0) or np.any(load_invweight < 0) or np.any(torque_limit < 0):
        raise ValueError('expected nonzero gear, positive inertia and nonnegative mobility and capacity')
    if direction.shape != (nu,) or not np.all((direction == 1) | (direction == -1)):
        raise ValueError('expected (nu,) directions +1 or -1')
    direction = direction.astype(dtype, copy=False)
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a positive finite scalar timestep')
    enabled = np.broadcast_to(enabled, qvel.shape)
    reset = np.broadcast_to(reset, (nenv,))[:, None]
    if previous.shape != qvel.shape or any(mask.dtype != np.bool_ for mask in (previous, enabled, reset)):
        raise ValueError('expected boolean history and masks')

    free_rotor = rotor_velocity + dt * motor_torque / rotor_inertia
    free_load = qvel + dt * qfrc_applied * load_invweight
    closing = direction * (free_rotor - gear * free_load)
    retained = (closing == 0) & previous & ~reset
    engaged = enabled & (torque_limit > 0) & ((closing > 0) | retained)
    response = 1 / rotor_inertia + gear * gear * load_invweight
    impulse = np.where(engaged, direction * np.minimum(closing / response, dt * torque_limit), 0)
    rotor = free_rotor - impulse / rotor_inertia
    load = free_load + gear * impulse * load_invweight
    force = impulse / dt
    return OverrunningResult(rotor, load, engaged, impulse, force, gear * force, engaged.copy())
