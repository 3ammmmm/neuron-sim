"""Batched first-order drives with piecewise constant control."""

from typing import NamedTuple

import numpy as np


class DriveResult(NamedTuple):
    act: np.ndarray
    actuator_force: np.ndarray


def run(act, ctrl, timestep, tau_rise, tau_release, ctrlrange, actrange, gain, bias,
        *, enabled=True, reset=False) -> DriveResult:
    """Return the next act and its affine force without modifying inputs.

    act and ctrl are (nenv, nu), ranges (nu, 2), other drive parameters
    (nu,), all in the same floating precision. timestep is scalar. Boolean
    reset selects environments (nenv,) or all/none; enabled broadcasts to act.

    Reset starts the step at zero clipped to actrange. Disabled drives hold
    that starting state and exert no force. A rising clipped control uses
    tau_rise, a falling one tau_release. Zero tau tracks even at zero dt.
    Activation limits apply to the state, not to the control target.
    """
    dtype = act.dtype
    if act.ndim != 2 or dtype not in (np.float32, np.float64) or ctrl.shape != act.shape or ctrl.dtype != dtype:
        raise ValueError('expected matching (nenv, nu) float32 or float64 act and ctrl')
    nenv, nu = act.shape
    for param in (tau_rise, tau_release, gain, bias):
        if param.shape != (nu,) or param.dtype != dtype or not np.isfinite(param).all():
            raise ValueError('expected finite (nu,) parameters in act precision')
    for bounds in (ctrlrange, actrange):
        if (bounds.shape != (nu, 2) or bounds.dtype != dtype or not np.isfinite(bounds).all()
                or np.any(bounds[:, 0] > bounds[:, 1])):
            raise ValueError('expected finite ordered (nu, 2) ranges in act precision')
    if np.any(tau_rise < 0) or np.any(tau_release < 0):
        raise ValueError('time constants must be nonnegative')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar timestep')
    enabled = np.broadcast_to(enabled, act.shape)
    reset = np.broadcast_to(reset, (nenv,))
    if enabled.dtype != np.bool_ or reset.dtype != np.bool_:
        raise ValueError('expected boolean enabled and reset masks')

    lower, upper = actrange.T
    start = np.clip(np.where(reset[:, None], 0, act), lower, upper)
    target = np.clip(np.where(enabled, ctrl, 0), *ctrlrange.T)
    tau = np.where(target > start, tau_rise, tau_release)
    fraction = -np.expm1(-dt / np.where(tau == 0, 1, tau))
    updated = np.where(tau == 0, target, start + fraction * (target - start))
    next_act = np.where(enabled, np.clip(updated, lower, upper), start)
    return DriveResult(next_act, np.where(enabled, gain * next_act + bias, 0))
