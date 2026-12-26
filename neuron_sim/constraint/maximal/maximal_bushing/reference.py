"""Six-axis bushings between pairs of maximal-coordinate bodies."""

from typing import NamedTuple

import numpy as np

from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.primitives.vector_math import reference as _math


class BushingResult(NamedTuple):
    error: np.ndarray
    relative_velocity: np.ndarray
    wrench: np.ndarray
    force: np.ndarray
    torque: np.ndarray
    elastic_energy: np.ndarray
    dissipation_rate: np.ndarray
    dissipated_energy: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray


def run(xpos, xquat, velocity, omega, mass, inertia, local_pos, local_quat,
        stiffness, damping, dt, fixed=False, valid=True) -> BushingResult:
    """Evaluate a linear bushing at step entry and advance both bodies once.

    Body states follow maximal_free_motion with two bodies per environment.
    COM-local mounts (2, 3) and unit wxyz (2, 4), and symmetric positive
    semidefinite (6, 6) material matrices may have a leading environment axis.
    Coincident, aligned mounts define rest. Six-vectors in mount 0 are linear
    then angular: displacement and principal rotation vector, relative twist
    at mount 1, and load on end 1. Angular speed is relative spin, not the
    derivative of the rotation vector. Both loads act at the same world point.

    Force and torque are world COM loads. Energy is the quadratic elastic
    form; dissipation is positive for loss and integrated at entry rate.
    Invalid pairs keep diagnostics and free motion but no loads or energy.
    """
    if xpos.shape[1:] != (2, 3):
        raise ValueError('expected two bodies per environment')
    dtype = xpos.dtype
    batch = (len(xpos),)
    valid = np.broadcast_to(valid, batch)
    if valid.dtype != np.bool_:
        raise ValueError('expected boolean valid mask')
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), batch)
    local_pos = np.broadcast_to(np.asarray(local_pos, dtype=dtype), xpos.shape)
    local_quat = np.broadcast_to(np.asarray(local_quat, dtype=dtype), xquat.shape)
    stiffness, damping = (np.broadcast_to(np.asarray(value, dtype=dtype), batch + (6, 6))
                          for value in (stiffness, damping))

    frame = _math.quat_mul(xquat, local_quat)
    inverse = _math.quat_inv(frame[:, 0])
    delta = _math.quat_mul(inverse, frame[:, 1])
    largest = np.argmax(np.abs(delta[:, 1:]), axis=1, keepdims=True)
    tie = np.take_along_axis(delta[:, 1:], largest, axis=1)
    sign = np.where(delta[:, :1] == 0, tie, delta[:, :1])
    axis, angle = _math.quat_to_axis_angle(np.where(sign < 0, -delta, delta))

    mounts = _math.rotate(local_pos, xquat)
    arm = np.stack((xpos[:, 1] - xpos[:, 0] + mounts[:, 1], mounts[:, 1]), axis=1)
    offset = _math.rotate(arm[:, 0] - mounts[:, 0], inverse)
    error = np.concatenate((offset, axis * angle[:, None]), axis=1)
    speed = velocity + np.cross(omega, arm)
    linear = _math.rotate(speed[:, 1] - speed[:, 0], inverse)
    angular = _math.rotate(omega[:, 1] - omega[:, 0], inverse)
    relative = np.concatenate((linear, angular), axis=1)

    elastic = (stiffness @ error[..., None])[..., 0]
    viscous = (damping @ relative[..., None])[..., 0]
    energy = np.where(valid, 0.5 * np.sum(error * elastic, axis=1), 0)
    loss = np.where(valid, np.sum(relative * viscous, axis=1), 0)
    wrench = np.where(valid[:, None], -elastic - viscous, 0)
    load = _math.rotate(wrench[:, :3], frame[:, 0])
    couple = _math.rotate(wrench[:, 3:], frame[:, 0])
    force = np.stack((-load, load), axis=1)
    torque = np.stack((-couple, couple), axis=1) + np.cross(arm, force)
    state = maximal_free_motion.run(xpos, xquat, velocity, omega, mass, inertia, force, torque, 0, dt, fixed)
    return BushingResult(error, relative, wrench, force, torque, energy, loss, dt * loss,
                         state.velocity, state.omega, state.xpos, state.xquat)
