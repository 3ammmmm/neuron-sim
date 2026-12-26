"""Constant-speed DC motor winding dynamics for a batched transmission."""

from typing import NamedTuple

import numpy as np


class MotorCurrentResult(NamedTuple):
    actuator_velocity: np.ndarray
    voltage: np.ndarray
    current: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    electrical_power: np.ndarray
    copper_loss: np.ndarray
    history: np.ndarray


def run(actuator_moment, qvel, voltage, previous, timestep, resistance, inductance,
        torque_constant, voltage_limit, current_limit) -> MotorCurrentResult:
    """Advance L di/dt = V - k omega - R i with constant inputs over one step.

    Moment (nenv, nu, nv), qvel (nenv, nv), voltage and previous current
    (nenv, nu) share float32 or float64 with the (nu,) motor parameters.
    The SI torque and back-EMF constants coincide. Limits are symmetric
    magnitudes. Clamp voltage before solving and current at the end of the
    step. Zero inductance gives instantaneous equilibrium even at zero dt.

    Power is signed terminal voltage times end current (negative for return
    to the supply); loss is instantaneous winding heat in watts. Pass history
    as previous on the next call. Inputs are not modified.
    """
    nenv, nu, nv = actuator_moment.shape
    dtype = qvel.dtype
    if dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64')
    if qvel.shape != (nenv, nv) or voltage.shape != (nenv, nu) or previous.shape != voltage.shape:
        raise ValueError('inconsistent velocity, voltage or current shape')
    params = resistance, inductance, torque_constant, voltage_limit, current_limit
    if any(param.shape != (nu,) for param in params):
        raise ValueError('expected (nu,) motor parameters')
    for field in (actuator_moment, qvel, voltage, previous, *params):
        if field.dtype != dtype or not np.isfinite(field).all():
            raise ValueError('expected finite arrays in qvel precision')
    if np.any(resistance <= 0) or np.any(inductance < 0):
        raise ValueError('expected positive resistance and nonnegative inductance')
    if np.any(voltage_limit < 0) or np.any(current_limit < 0):
        raise ValueError('expected nonnegative voltage and current limits')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar timestep')

    velocity = (actuator_moment @ qvel[..., None])[..., 0]
    applied = np.clip(voltage, -voltage_limit, voltage_limit)
    equilibrium = (applied - torque_constant * velocity) / resistance
    dynamic = inductance > 0
    exponent = -dt * resistance / np.where(dynamic, inductance, 1)
    transient = previous * np.exp(exponent) - equilibrium * np.expm1(exponent)
    current = np.clip(np.where(dynamic, transient, equilibrium), -current_limit, current_limit)
    force = torque_constant * current
    load = (actuator_moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return MotorCurrentResult(velocity, applied, current, force, load, applied * current,
                              resistance * current**2, current.copy())
