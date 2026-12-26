"""Second-order motor request notch followed by a limited series-elastic drive."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.drives.series_elastic_drive import reference as series_elastic_drive


class NotchResult(NamedTuple):
    rotor_velocity: np.ndarray
    deflection: np.ndarray
    qvel: np.ndarray
    motor_torque: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    filtered_ctrl: np.ndarray
    history: np.ndarray
    coeff: np.ndarray


def _coefficients(ctrl, dt, center_hz, bandwidth_hz):
    center, width = (np.asarray(value, dtype=ctrl.dtype) for value in (center_hz, bandwidth_hz))
    for field in (center, width):
        if field.shape not in ((), ctrl.shape[1:], ctrl.shape):
            raise ValueError('expected scalar, per-axis or per-request frequency')
        if not np.isfinite(field).all() or np.any(field <= 0) or np.any(field * dt >= 0.5):
            raise ValueError('center and bandwidth must be positive and below Nyquist')
    gain = 1 / (1 + np.tan(np.pi * (width * dt)))
    middle = -2 * gain * np.cos(2 * np.pi * (center * dt))
    gain, middle = np.broadcast_arrays(gain, middle)
    coeff = np.stack((gain, middle, gain, middle, 2 * gain - 1), axis=-1)
    return np.broadcast_to(coeff, (*ctrl.shape, 5))


def step(rotor_velocity, deflection, qvel, ctrl, qfrc_applied, load_invweight, timestep,
         gear, rotor_inertia, stiffness, damping, ctrlrange, *, center_hz, bandwidth_hz,
         history=None, enabled=True, reset=False) -> NotchResult:
    """Advance one physical step with a unity-DC notch of given -3 dB width.

    Frequencies and boolean enabled are scalar, (nu,) or (nenv, nu).
    Return designed b0,b1,b2,a1,a2 per request, even in bypass. Changes
    take effect immediately using the last two physical samples, without
    resampling. History is (nenv, nu, 4): x[-1], x[-2], y[-1], y[-2],
    where y is pre-limit filtered_ctrl (raw ctrl while bypassed). Missing
    history starts at zero. Boolean reset per environment clears both
    filter and mechanical states before consuming the current sample.
    """
    if ctrl.ndim != 2 or ctrl.dtype not in (np.float32, np.float64):
        raise ValueError('expected (nenv, nu) float32 or float64 ctrl')
    dt = np.asarray(timestep, dtype=ctrl.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite scalar timestep')
    enabled = np.asarray(enabled)
    reset = np.broadcast_to(reset, ctrl.shape[:1])
    if enabled.shape not in ((), ctrl.shape[1:], ctrl.shape) or enabled.dtype != bool or reset.dtype != bool:
        raise ValueError('expected boolean enabled and reset masks')
    coeff = _coefficients(ctrl, dt, center_hz, bandwidth_hz)
    if history is None:
        history = np.zeros((*ctrl.shape, 4), ctrl.dtype)
    if history.shape != (*ctrl.shape, 4) or history.dtype != ctrl.dtype:
        raise ValueError('expected four history samples per request in ctrl precision')
    x1, x2, y1, y2 = np.moveaxis(np.where(reset[:, None, None], 0, history), -1, 0)
    b0, b1, b2, a1, a2 = np.moveaxis(coeff, -1, 0)
    filtered = np.where(enabled, b0 * ctrl + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2, ctrl)
    next_history = np.stack((ctrl, x1, filtered, y1), axis=-1)
    response = series_elastic_drive.step(rotor_velocity, deflection, qvel, filtered, qfrc_applied,
                                         load_invweight, dt, gear, rotor_inertia, stiffness, damping,
                                         ctrlrange, reset=reset)
    return NotchResult(*response, filtered, next_history, coeff)
