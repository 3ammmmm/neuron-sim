# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Independent muscle formulas; no actuation registration or force projection."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="actuation_muscle",
    summary="Muscle activation dynamics, active gain and passive force formulas.",
    reference=("muscle_dynamics", "muscle_gain", "muscle_bias"),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

_MINVAL = 1e-15


def muscle_dynamics(ctrl, act, prm):
    """Return act_dot (nenv, nu) from ctrl/act (nenv, nu), prm (nu, >=3).

    prm starts with (tau_act, tau_deact, smoothing_width). Inputs use the
    same float32 or float64 dtype; no inputs are modified.
    """
    actclamp = np.clip(act, 0, 1)
    factor = 0.5 + 1.5 * actclamp
    tau_act = prm[..., 0] * factor
    tau_deact = prm[..., 1] / factor
    smoothing_width = prm[..., 2]
    dctrl = np.clip(ctrl, 0, 1) - act
    hard = smoothing_width < _MINVAL
    sigmoid_arg = np.clip(dctrl / np.where(hard, 1, smoothing_width) + 0.5, 0, 1)
    sigmoid = sigmoid_arg**3 * (3 * sigmoid_arg * (2 * sigmoid_arg - 5) + 10)
    tau_smooth = tau_deact + (tau_act - tau_deact) * sigmoid
    tau = np.where(hard, np.where(dctrl > 0, tau_act, tau_deact), tau_smooth)
    return dctrl / np.maximum(_MINVAL, tau)


def _length_force(length, lengthrange, acc0, prm):
    force = np.where(prm[..., 2] < 0, prm[..., 3] / np.maximum(_MINVAL, acc0), prm[..., 2])
    optimum = (lengthrange[..., 1] - lengthrange[..., 0]) / np.maximum(_MINVAL, prm[..., 1] - prm[..., 0])
    normalized = prm[..., 0] + (length - lengthrange[..., 0]) / np.maximum(_MINVAL, optimum)
    return normalized, optimum, force


def muscle_gain(length, vel, lengthrange, acc0, prm):
    """Return active gain (nenv, nu), to multiply by activation externally.

    length/vel: (nenv, nu); lengthrange: (nu, 2); acc0: (nu,);
    prm: (nu, >=9), starting with (range_lo, range_hi, force, scale,
    lmin, lmax, vmax, fpmax, fvmax). All inputs have matching float dtype.
    """
    normalized, optimum, force = _length_force(length, lengthrange, acc0, prm)
    lmin, lmax = prm[..., 4], prm[..., 5]
    lower_mid = 0.5 * (lmin + 1)
    upper_mid = 0.5 * (1 + lmax)
    lower_outer = 0.5 * ((normalized - lmin) / np.maximum(_MINVAL, lower_mid - lmin))**2
    lower_inner = 1 - 0.5 * ((1 - normalized) / np.maximum(_MINVAL, 1 - lower_mid))**2
    upper_inner = 1 - 0.5 * ((normalized - 1) / np.maximum(_MINVAL, upper_mid - 1))**2
    upper_outer = 0.5 * ((lmax - normalized) / np.maximum(_MINVAL, lmax - upper_mid))**2
    length_gain = np.where(normalized <= upper_mid, upper_inner, upper_outer)
    length_gain = np.where(normalized <= 1, lower_inner, length_gain)
    length_gain = np.where(normalized <= lower_mid, lower_outer, length_gain)
    length_gain = np.where((lmin <= normalized) & (normalized <= lmax), length_gain, 0)

    velocity = vel / np.maximum(_MINVAL, optimum * prm[..., 6])
    fvmax = prm[..., 8]
    threshold = fvmax - 1
    velocity_gain = np.where(velocity <= threshold,
                             fvmax - (threshold - velocity)**2 / np.maximum(_MINVAL, threshold), fvmax)
    velocity_gain = np.where(velocity <= 0, (velocity + 1)**2, velocity_gain)
    velocity_gain = np.where(velocity <= -1, 0, velocity_gain)
    return -force * length_gain * velocity_gain


def muscle_bias(length, lengthrange, acc0, prm):
    """Return passive force (nenv, nu), with the same parameter layout as gain.

    length: (nenv, nu); lengthrange: (nu, 2); acc0: (nu,); prm: (nu, >=9).
    All inputs have matching float32 or float64 dtype and remain unchanged.
    """
    normalized, _, force = _length_force(length, lengthrange, acc0, prm)
    upper_mid = 0.5 * (1 + prm[..., 5])
    denominator = np.maximum(_MINVAL, upper_mid - 1)
    quadratic = -force * prm[..., 7] * 0.5 * ((normalized - 1) / denominator)**2
    linear = -force * prm[..., 7] * (0.5 + (normalized - upper_mid) / denominator)
    return np.where(normalized <= 1, 0, np.where(normalized <= upper_mid, quadratic, linear))
