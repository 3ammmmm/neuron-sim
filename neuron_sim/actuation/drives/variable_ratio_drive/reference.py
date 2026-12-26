"""Variable transmission with a power port conjugate to its signed ratio."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.drives.drive_power_efficiency import reference as drive_power_efficiency
from neuron_sim.actuation.drives.drive_slew import reference as drive_slew
from neuron_sim.actuation.drives.motor_envelope import reference as motor_envelope


class VariableRatioResult(NamedTuple):
    ratio: np.ndarray
    ratio_rate: np.ndarray
    input_length: np.ndarray
    adjustment_velocity: np.ndarray
    input_velocity: np.ndarray
    motor_torque: np.ndarray
    saturated: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    adjustment_force: np.ndarray
    shaft_power: np.ndarray
    load_power: np.ndarray
    adjustment_power: np.ndarray
    adjustment_work: np.ndarray
    loss_power: np.ndarray
    history: np.ndarray


def run(actuator_length, actuator_moment, qvel, command, previous, target, dt, rise, fall, lower, upper,
        speed, drive, brake, drive_efficiency, regen_efficiency) -> VariableRatioResult:
    """Evaluate input travel r*x at the applied ratio, without modifying state.

    Output travel x, command, previous and target are (nenv, nu), its moment
    is (nenv, nu, nv), qvel is (nenv, nv). These and the (nu, nk) motor
    tables share float32 or float64 precision. Bounds, asymmetric rates and
    efficiencies broadcast to previous. Feed history back as previous;
    restore selected rows from a checkpoint before calling to resume them.
    Zero dt freezes the ratio and gives zero rate.

    Efficiency acts upstream of both ports, according to total shaft power.
    Positive adjustment_force acts on the ratio setter in the increasing-r
    direction. Shaft power = load + adjustment + loss; adjustment_work is
    the signed work delivered to the setter at this step's sampled effort.
    """
    if previous.ndim != 2:
        raise ValueError('expected (nenv, nu) ratio history')
    nenv, nu = previous.shape
    if (qvel.ndim != 2 or qvel.shape[0] != nenv or actuator_moment.shape != (nenv, nu, qvel.shape[1])
            or actuator_length.shape != previous.shape or command.shape != previous.shape):
        raise ValueError('inconsistent transmission shapes')
    for field in (actuator_length, actuator_moment, qvel, command):
        if field.dtype != previous.dtype or not np.isfinite(field).all():
            raise ValueError('expected finite transmission data in ratio precision')

    slew = drive_slew.run(previous, target, dt, rise, fall, lower, upper)
    ratio = slew.ctrl
    dt = np.asarray(dt, dtype=ratio.dtype)
    delta = ratio - previous
    rate = delta / dt if dt else np.zeros_like(ratio)
    velocity = (actuator_moment @ qvel[..., None])[..., 0]
    extra = actuator_length * rate
    shaft = ratio * velocity + extra

    unit = np.ones((nenv, 1), dtype=ratio.dtype)
    projection = shaft[..., None]
    motor = motor_envelope.run(projection, unit, command, speed, drive, brake)
    transfer = drive_power_efficiency.run(projection, unit, motor.actuator_force, drive_efficiency, regen_efficiency)
    force = transfer.actuator_force * ratio
    reaction = transfer.actuator_force * actuator_length
    load = (actuator_moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return VariableRatioResult(ratio, rate, ratio * actuator_length, extra, shaft, motor.actuator_force,
                               motor.saturated, force, load, reaction, motor.shaft_power, force * velocity,
                               reaction * rate, reaction * delta, transfer.loss_power, slew.history)
