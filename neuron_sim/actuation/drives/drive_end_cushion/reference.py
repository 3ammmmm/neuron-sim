"""Progressive unilateral cushions in actuator length space."""

from typing import NamedTuple

import numpy as np


class CushionResult(NamedTuple):
    actuator_velocity: np.ndarray
    cushion_force: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    stored_energy: np.ndarray
    dissipated_power: np.ndarray


def run(actuator_moment, qvel, actuator_length, command, onset, stiffness, cubic,
        compression, rebound, *, enabled=True) -> CushionResult:
    """Evaluate instantaneous forces and energy without integrating a step.

    J (nenv, nu, nv) maps qvel (nenv, nv) to length rates. Length and
    command are (nenv, nu); each (nu, 2) model array lists lower then upper
    end. The closed interval between onset lengths is cushion-free.
    Disabled slots (boolean broadcast to command) contribute no outputs.

    At depth x > 0 the inward spring magnitude is k*x + cubic*x**3.
    Damping adds compression*xdot on entry and rebound*xdot on exit,
    limited so the net cushion never pulls. Dissipation is the power
    lost to the applied damping only, including during clipped release.
    """
    nenv, nu, nv = actuator_moment.shape
    dtype = actuator_length.dtype
    model = onset, stiffness, cubic, compression, rebound
    if dtype not in (np.float32, np.float64) or any(
            field.dtype != dtype for field in (actuator_moment, qvel, command, *model)):
        raise ValueError('expected matching float32 or float64 arrays')
    if qvel.shape != (nenv, nv) or actuator_length.shape != (nenv, nu) or command.shape != (nenv, nu):
        raise ValueError('inconsistent transmission or drive shapes')
    if any(field.shape != (nu, 2) or not np.isfinite(field).all() for field in model):
        raise ValueError('expected finite (nu, 2) model parameters')
    if np.any(onset[:, 0] > onset[:, 1]) or any(np.any(field < 0) for field in model[1:]):
        raise ValueError('expected ordered onsets and nonnegative coefficients')
    enabled = np.broadcast_to(enabled, command.shape)
    if enabled.dtype != np.bool_:
        raise ValueError('expected boolean enabled mask')

    moment = np.where(enabled[..., None], actuator_moment, 0)
    velocity = (moment @ qvel[..., None])[..., 0]
    inward = np.array([1, -1], dtype=dtype)
    depth = np.maximum(inward * (onset - actuator_length[..., None]), 0)
    depth = np.where(enabled[..., None], depth, 0)
    rate = np.where(depth > 0, -inward * velocity[..., None], 0)
    square = depth * depth
    spring = depth * (stiffness + cubic * square)
    damping = np.maximum(-spring, np.where(rate > 0, compression, rebound) * rate)
    cushion = np.sum(inward * (spring + damping), axis=-1)
    energy = np.sum(square * (0.5 * stiffness + 0.25 * cubic * square), axis=-1)
    loss = np.sum(damping * rate, axis=-1)
    force = np.where(enabled, command + cushion, 0)
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return CushionResult(velocity, cushion, force, load, energy, loss)
