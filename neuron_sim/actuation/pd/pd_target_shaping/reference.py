"""Rate-limited position references for implicit transmission PD."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.transmission_pd import reference as transmission_pd


class StepResult(NamedTuple):
    target_length: np.ndarray
    target_velocity: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    delta_qvel: np.ndarray
    history: tuple[np.ndarray, np.ndarray]


def _approach(error, dt, acc_min, acc_max):
    """Invert the discrete stopping distance for a constant command.

    For n moving steps the sum of speeds under maximum braking is
    n * speed - brake * n * (n - 1) / 2. With no braking authority
    only the distance of the current step can be guarded.
    """
    brake = dt * np.where(error > 0, -acc_min, acc_max)
    speed = np.abs(error) / dt
    ratio = np.divide(speed, brake, out=np.zeros_like(speed), where=brake > 0)
    steps = np.maximum(1, np.ceil(np.sqrt(2 * ratio + 0.25) - 0.5))
    return np.copysign(speed / steps + brake * (steps - 1) / 2, error)


def step(inertia, actuator_moment, actuator_length, actuator_velocity, command,
         previous_length, previous_velocity, kp, kd, timestep, velocity_min, velocity_max,
         acceleration_min, acceleration_max, *, reset=False, enabled=True,
         force_min=-np.inf, force_max=np.inf, qfrc_applied=0):
    """Shape each actuator reference, then solve the coupled end-step feedback.

    Shapes follow transmission_pd.step. Signed velocity and acceleration
    intervals include zero. Reset slots start at measured length and rest
    instead of advancing this step. Disabled slots hold history. Both masks
    broadcast to (nenv, nu); use (nenv, 1) to reset whole environments.

    Advance length at the new reference velocity. If a sudden command leaves
    too little room to stop, brake as hard as allowed rather than teleport.
    Feed the independent history pair back as previous_length/velocity;
    delta_qvel is the actual generalized velocity change after force limits.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    moment = np.asarray(actuator_moment, dtype=dtype)
    if dtype not in (np.float32, np.float64) or moment.ndim != 3:
        raise ValueError('Expected floating inertia and batched actuator moments')
    shape = moment.shape[:2]
    dt = np.asarray(timestep, dtype=dtype)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (shape[0], 1))
    if not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError('Expected finite positive timestep')
    enabled, reset = (np.broadcast_to(mask, shape) for mask in (enabled, reset))
    if enabled.dtype != np.bool_ or reset.dtype != np.bool_:
        raise ValueError('Expected boolean masks')
    length, command, position, velocity, vmin, vmax, amin, amax = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        for value in (actuator_length, command, previous_length, previous_velocity,
                      velocity_min, velocity_max, acceleration_min, acceleration_max)
    )
    if not all(np.isfinite(bound).all() for bound in (vmin, vmax, amin, amax)) or np.any(
            (vmin > 0) | (vmax < 0) | (amin > 0) | (amax < 0)):
        raise ValueError('Expected finite intervals containing zero')
    restart = reset & enabled
    position = np.where(restart, length, position)
    velocity = np.where(restart, 0, velocity)
    command = np.where(enabled & ~reset, command, position)
    if not all(np.isfinite(value).all() for value in (position, velocity, command)) or np.any(
            enabled & ((velocity < vmin) | (velocity > vmax))):
        raise ValueError('Expected finite references and in-range previous velocity')

    desired = _approach(command - position, dt, amin, amax)
    low = np.maximum(vmin, velocity + dt * amin)
    high = np.minimum(vmax, velocity + dt * amax)
    target_velocity = np.where(enabled, np.clip(desired, low, high), velocity)
    arrives = target_velocity == (command - position) / dt
    advanced = np.where(arrives, command, position + dt * target_velocity)
    target_length = np.where(enabled, advanced, position)
    _, force, load, delta = transmission_pd.step(
        inertia, moment, length, actuator_velocity, target_length, target_velocity,
        kp, kd, dt, force_min, force_max, enabled, qfrc_applied,
    )
    return StepResult(target_length, target_velocity, force, load, delta,
                      (target_length.copy(), target_velocity.copy()))
