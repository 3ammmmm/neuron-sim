"""Exact zero-order-hold response of batched second-order drives."""

from typing import NamedTuple

import numpy as np


class DriveResult(NamedTuple):
    act: np.ndarray
    act_dot: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray


def _transition(omega, damping, dt):
    """Return the four entries of exp(dt A) for (act - ctrl, act_dot)."""
    decay = damping * omega
    envelope = np.exp(-decay * dt)
    cosine = envelope.copy()
    sine = dt * envelope

    under = damping < 1
    freq = omega[under] * np.sqrt(1 - damping[under] ** 2)
    cosine[under] *= np.cos(freq * dt)
    sine[under] = envelope[under] * np.sin(freq * dt) / freq

    over = damping > 1
    ratio = damping[over]
    root = np.sqrt(ratio ** 2 - 1)
    slow = np.exp(-omega[over] * dt / (ratio + root))
    gap = 2 * omega[over] * root
    difference = -slow * np.expm1(-gap * dt)
    cosine[over] = slow - difference / 2
    sine[over] = difference / gap
    return cosine + decay * sine, sine, -omega ** 2 * sine, cosine - decay * sine


def run(act, act_dot, ctrl, timestep, omega, damping, actrange, gain, bias, actuator_moment,
        *, enabled=True, reset=False) -> DriveResult:
    """Advance a'' = omega² (ctrl - a) - 2 damping omega a' with constant ctrl.

    States and ctrl are (nenv, nu); omega (rad/s), damping ratio, gain and
    bias are (nu,), actrange is (nu, 2). Supply current (nenv, nu, nv)
    moment rows each step. All arrays share the state precision.

    Reset (nenv,) starts selected environments at clipped zero and rest.
    Disabled slots (mask broadcast to act) hold this starting state and
    exert no force. Project only at step end, removing outward velocity
    even on exact hits. Pass both returned states to the next call.
    """
    dtype = act.dtype
    if act.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected (nenv, nu) float32 or float64 act')
    nenv, nu = act.shape
    if any(value.shape != act.shape or value.dtype != dtype for value in (act_dot, ctrl)):
        raise ValueError('act_dot and ctrl must match act')
    if actuator_moment.ndim != 3 or actuator_moment.shape[:2] != act.shape or actuator_moment.dtype != dtype:
        raise ValueError('expected (nenv, nu, nv) actuator_moment in act precision')
    for param in (omega, damping, gain, bias):
        if param.shape != (nu,) or param.dtype != dtype or not np.isfinite(param).all():
            raise ValueError('expected finite (nu,) parameters in act precision')
    if np.any(omega <= 0) or np.any(damping < 0):
        raise ValueError('omega must be positive and damping nonnegative')
    if actrange.shape != (nu, 2) or actrange.dtype != dtype or not np.isfinite(actrange).all():
        raise ValueError('expected finite (nu, 2) actrange in act precision')
    lower, upper = actrange.T
    if np.any(lower > upper):
        raise ValueError('reversed actrange')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar timestep')
    enabled = np.broadcast_to(enabled, act.shape)
    reset = np.broadcast_to(reset, (nenv,))[:, None]
    if enabled.dtype != np.bool_ or reset.dtype != np.bool_:
        raise ValueError('expected boolean masks')

    start = np.where(reset, np.clip(dtype.type(0), lower, upper), act)
    velocity = np.where(reset, 0, act_dot)
    target = np.where(enabled, ctrl, start)
    pos_pos, pos_vel, vel_pos, vel_vel = _transition(omega, damping, dt)
    offset = start - target
    position = target + pos_pos * offset + pos_vel * velocity if dt else start
    speed = vel_pos * offset + vel_vel * velocity
    outward = ((position >= upper) & (speed > 0)) | ((position <= lower) & (speed < 0))
    next_act = np.where(enabled, np.clip(position, lower, upper), start)
    next_dot = np.where(enabled, np.where(outward, 0, speed), velocity)
    force = np.where(enabled, gain * next_act + bias, 0)
    moment = np.where(enabled[..., None], actuator_moment, 0)
    return DriveResult(next_act, next_dot, force, np.einsum('euv,eu->ev', moment, force))
