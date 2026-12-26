"""Backward Euler for independent series-elastic rotor/load pairs."""

from typing import NamedTuple

import numpy as np


class SeriesElasticResult(NamedTuple):
    rotor_velocity: np.ndarray
    deflection: np.ndarray
    qvel: np.ndarray
    motor_torque: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray


def step(rotor_velocity, deflection, qvel, ctrl, qfrc_applied, load_invweight, timestep,
         gear, rotor_inertia, stiffness, damping, ctrlrange, *, reset=False) -> SeriesElasticResult:
    """Advance (nenv, nu) states without mutating inputs, in their common precision.

    Gear is signed rotor travel per load travel. Deflection is rotor angle
    minus gear times load angle relative to rest. The end-of-step spring and
    damper torque acts negatively on the rotor and through gear on the load.
    ctrlrange (nu, 2) limits motor torque only, not stored spring energy.
    Gear, inertia, stiffness and damping are (nu,); load_invweight is the
    (nenv, nu) inverse load inertia, zero for prescribed velocity. Boolean
    reset (scalar or per environment) zeros all three states before stepping.
    """
    dtype = qvel.dtype
    if qvel.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected (nenv, nu) float32 or float64 qvel')
    nenv, nu = qvel.shape
    for field in (rotor_velocity, deflection, ctrl, qfrc_applied, load_invweight):
        if field.shape != qvel.shape or field.dtype != dtype:
            raise ValueError('expected data matching qvel shape and precision')
    for param in (gear, rotor_inertia, stiffness, damping):
        if param.shape != (nu,) or param.dtype != dtype or not np.isfinite(param).all():
            raise ValueError('expected finite (nu,) parameters in qvel precision')
    if (np.any(rotor_inertia <= 0) or np.any(stiffness < 0) or np.any(damping < 0)
            or not np.isfinite(load_invweight).all() or np.any(load_invweight < 0)):
        raise ValueError('expected positive inertia and nonnegative stiffness, damping and inverse load inertia')
    if (ctrlrange.shape != (nu, 2) or ctrlrange.dtype != dtype or not np.isfinite(ctrlrange).all()
            or np.any(ctrlrange[:, 0] > ctrlrange[:, 1])):
        raise ValueError('expected finite ordered (nu, 2) motor limits in qvel precision')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar timestep')
    reset = np.broadcast_to(reset, (nenv,))[:, None]
    if reset.dtype != np.bool_:
        raise ValueError('expected boolean reset')

    motor = np.clip(ctrl, *ctrlrange.T)
    start = np.where(reset, 0, deflection)
    rotor_step = dt / rotor_inertia
    load_step = dt * load_invweight
    free_rotor = np.where(reset, 0, rotor_velocity) + rotor_step * motor
    free_load = np.where(reset, 0, qvel) + load_step * qfrc_applied
    feedback = damping + dt * stiffness
    response = rotor_step + gear * gear * load_step
    force = (stiffness * start + feedback * (free_rotor - gear * free_load)) / (1 + feedback * response)
    transmitted = gear * force
    rotor = free_rotor - rotor_step * force
    load = free_load + load_step * transmitted
    stretch = start + dt * (rotor - gear * load)
    return SeriesElasticResult(rotor, stretch, load, motor, force, transmitted)
