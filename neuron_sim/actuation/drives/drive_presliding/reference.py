"""Batched presliding friction at the actuator side of a transmission."""

from typing import NamedTuple

import numpy as np


class PreslidingResult(NamedTuple):
    displacement: np.ndarray
    actuator_velocity: np.ndarray
    friction_force: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray


def run(actuator_moment, qvel, command, displacement, timestep, stiffness, static_friction,
        dynamic_friction, stribeck_velocity, viscous, *, enabled=True, reset=False) -> PreslidingResult:
    """Advance one constant-speed step; feed displacement back on the next call.

    J = actuator_moment (nenv, nu, nv), qvel (nenv, nv), command and
    displacement (nenv, nu), and model parameters (nu,) share float precision.
    Boolean reset (nenv,) clears history before stepping. Disabled slots
    (enabled broadcasts to command) hold that initial state and output zeros.

    For v = J qvel and dry force limit G = Fc + (Fs-Fc) exp(-(v/vs)^2),
    dz/dt = v - k |v| z / G. Integrate exactly toward sign(v) G/k with
    exponential decay, using expm1 for the small-step input weight. Rest or
    zero dt preserves preload. Zero G removes the dry state and leaves only
    viscous drag. Subtract k z_next + viscous v from command before J.T.
    """
    dtype = displacement.dtype
    model = stiffness, static_friction, dynamic_friction, stribeck_velocity, viscous
    if dtype not in (np.float32, np.float64) or any(
            field.dtype != dtype for field in (actuator_moment, qvel, command, *model)):
        raise ValueError('expected matching float32 or float64 arrays')
    nenv, nu, nv = actuator_moment.shape
    if qvel.shape != (nenv, nv) or command.shape != (nenv, nu) or displacement.shape != command.shape:
        raise ValueError('inconsistent transmission or drive shapes')
    if any(field.shape != (nu,) or not np.isfinite(field).all() for field in model):
        raise ValueError('expected finite (nu,) model parameters')
    if (np.any(stiffness <= 0) or np.any(stribeck_velocity <= 0) or np.any(viscous < 0)
            or np.any(dynamic_friction < 0) or np.any(static_friction < dynamic_friction)):
        raise ValueError('require k, vs > 0, Fs >= Fc >= 0 and viscous >= 0')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar timestep')
    enabled = np.broadcast_to(enabled, command.shape)
    reset = np.broadcast_to(reset, (nenv,))
    if enabled.dtype != np.bool_ or reset.dtype != np.bool_:
        raise ValueError('expected boolean enabled and reset masks')

    moment = np.where(enabled[..., None], actuator_moment, 0)
    velocity = (moment @ qvel[..., None])[..., 0]
    start = np.where(reset[:, None], 0, displacement)
    limit = dynamic_friction + (static_friction - dynamic_friction) * np.exp(-np.square(velocity / stribeck_velocity))
    distance = limit / stiffness
    exponent = -dt * np.abs(velocity) / np.where(distance > 0, distance, 1)
    target = np.sign(velocity) * distance
    updated = np.exp(exponent) * start - np.expm1(exponent) * target
    updated = np.where((velocity == 0) | (dt == 0), start, updated)
    state = np.where(enabled, np.where(distance > 0, updated, 0), start)
    friction = np.where(enabled, stiffness * state + viscous * velocity, 0)
    force = np.where(enabled, command - friction, 0)
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return PreslidingResult(state, velocity, friction, force, load)
