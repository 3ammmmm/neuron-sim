"""Directional mechanical efficiency of batched actuator transmissions."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class EfficiencyResult(NamedTuple):
    actuator_velocity: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    drive_power: np.ndarray
    output_power: np.ndarray
    loss_power: np.ndarray


def run(actuator_moment, qvel, drive_torque, drive_efficiency, regen_efficiency) -> EfficiencyResult:
    """Map drive-side torque through a signed moment matrix at fixed qvel.

    Moment (nenv, nu, nv), qvel (nenv, nv) and torque (nenv, nu) share
    float32 or float64 precision. Both efficiencies broadcast to (nenv, nu)
    and must be in (0, 1] even on idle channels. Positive power flows from
    drive to load; during regeneration the drive receives only a fraction
    of the power extracted from the load. At rest torque passes unchanged.
    Zero commands give zero effort. Only qfrc_actuator sums shared channels.
    """
    moment, qvel, torque = map(np.asarray, (actuator_moment, qvel, drive_torque))
    dtype = qvel.dtype
    if dtype not in (np.float32, np.float64) or moment.dtype != dtype or torque.dtype != dtype:
        raise ValueError('expected matching float32 or float64 arrays')
    nenv, nu, nv = moment.shape
    if qvel.shape != (nenv, nv) or torque.shape != (nenv, nu):
        raise ValueError('inconsistent velocity or drive torque shape')

    def efficiency(value):
        value = np.asarray(value)
        if value.dtype.kind not in 'fiu' or not np.all((value > 0) & (value <= 1)):
            raise ValueError('expected efficiency in (0, 1]')
        value = value.astype(dtype, copy=False)
        if np.any(value == 0):
            raise ValueError('efficiency underflows at working precision')
        return np.broadcast_to(value, torque.shape)

    drive = efficiency(drive_efficiency)
    regen = efficiency(regen_efficiency)
    velocity = _math._dot(moment, qvel[:, None, :])
    moving = (velocity != 0) & (torque != 0)
    returning = np.signbit(velocity) != np.signbit(torque)
    force = torque.copy()
    np.multiply(torque, drive, out=force, where=moving & ~returning)
    np.divide(torque, regen, out=force, where=moving & returning)
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    drive_power = torque * velocity
    output_power = force * velocity
    return EfficiencyResult(velocity, force, load, drive_power, output_power, drive_power - output_power)
