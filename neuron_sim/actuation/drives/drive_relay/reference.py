"""Three-position feedback relays with dwell and first-order activation."""

from typing import NamedTuple

import numpy as np


class RelayResult(NamedTuple):
    mode: np.ndarray
    elapsed: np.ndarray
    act: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray


def run(mode, elapsed, act, ctrl, feedback, actuator_moment, timestep, engage, release, min_dwell, tau, gain,
        *, enabled=True, reset=False) -> RelayResult:
    """Feed mode (int8), elapsed seconds and act back into the next frame.

    State and signals are (nenv, nu), moments (nenv, nu, nv), parameters
    (nu,); all reals share float32 or float64 precision. Environment reset
    clears history before sampling. Disabled slots freeze that history and
    exert no force. enabled broadcasts to mode, reset to (nenv,).

    Sample once at frame start when elapsed >= min_dwell, even from off.
    Nonzero ctrl - feedback at or beyond engage selects its sign directly,
    including reversal. Otherwise retain only a matching direction strictly
    beyond release. Engagement wins ties; zero error always requests off.
    A change restarts elapsed at zero. Charge the entire scalar timestep to
    the selected mode and relax act toward it (zero tau tracks even at dt=0).
    """
    dtype = act.dtype
    if act.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected (nenv, nu) float32 or float64 act')
    nenv, nu = act.shape
    if mode.shape != act.shape or mode.dtype != np.int8 or np.any((mode < -1) | (mode > 1)):
        raise ValueError('expected int8 relay modes -1, 0, 1')
    if any(field.shape != act.shape or field.dtype != dtype for field in (elapsed, ctrl, feedback)):
        raise ValueError('expected matching signals and elapsed time')
    if actuator_moment.ndim != 3 or actuator_moment.shape[:2] != act.shape or actuator_moment.dtype != dtype:
        raise ValueError('expected (nenv, nu, nv) moments in act precision')
    for param in (engage, release, min_dwell, tau, gain):
        if param.shape != (nu,) or param.dtype != dtype or not np.isfinite(param).all():
            raise ValueError('expected finite (nu,) parameters in act precision')
    if np.any((release < 0) | (engage < release) | (min_dwell < 0) | (tau < 0)):
        raise ValueError('expected engage >= release >= 0 and nonnegative times')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar timestep')
    enabled = np.broadcast_to(enabled, act.shape)
    reset = np.broadcast_to(reset, (nenv,))[:, None]
    if enabled.dtype != np.bool_ or reset.dtype != np.bool_:
        raise ValueError('expected boolean enabled and reset masks')

    previous = np.where(reset, 0, mode)
    age = np.where(reset, 0, elapsed)
    start = np.where(reset, 0, act)
    if np.any(age < 0) or not np.isfinite(age).all() or not np.isfinite(start).all():
        raise ValueError('expected finite history and nonnegative elapsed time')
    error = np.where(enabled, ctrl, 0) - np.where(enabled, feedback, 0)
    moment = np.where(enabled[..., None], actuator_moment, 0)
    if not np.isfinite(error).all() or not np.isfinite(moment).all():
        raise ValueError('expected finite active errors and moments')
    held = np.where(previous * error > release, previous, 0)
    target = np.where(np.abs(error) >= engage, np.sign(error).astype(np.int8), held)
    selected = np.where(enabled & (age >= min_dwell), target, previous)
    elapsed = np.where(selected != previous, 0, age) + np.where(enabled, dt, 0)
    fraction = -np.expm1(-dt / np.where(tau == 0, 1, tau))
    response = np.where(tau == 0, selected, start + fraction * (selected - start))
    act = np.where(enabled, response, start)
    force = np.where(enabled, gain * act, 0)
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return RelayResult(selected, elapsed, act, force, load)
