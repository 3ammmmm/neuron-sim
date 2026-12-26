"""Shortest-arc views of already located orientation intervals."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class OrientationHistoryView(NamedTuple):
    quat: np.ndarray
    delta_quat: np.ndarray
    angvel_world: np.ndarray
    angvel_local: np.ndarray
    valid: np.ndarray


def _unit(quat):
    return _math.normalize(quat / np.max(np.abs(quat), axis=-1, keepdims=True))


def orientation_history_view(quat0, quat1, fraction, dt, *, valid=None) -> OrientationHistoryView:
    """Interpolate local-to-world wxyz samples (nenv, ..., 4) in input precision.

    fraction in [0, 1], positive duration dt and optional boolean validity of
    both samples have the leading shape. The first sign anchors the arc.
    delta_quat is the full world rotation q1 * inverse(q0); at exactly pi
    its first nonzero axis component is positive. Rates are rotation vectors
    per unit time in world and initial local coordinates, constant on the arc.
    Missing, degenerate or nonfinite intervals return zeros and valid=False.
    """
    quat0, quat1, fraction, dt = map(np.asarray, (quat0, quat1, fraction, dt))
    shape = quat0.shape[:-1]
    if not shape or quat0.shape[-1] != 4 or quat1.shape != quat0.shape:
        raise ValueError("expected matching (nenv, ..., 4) quaternions")
    if fraction.shape != shape or dt.shape != shape:
        raise ValueError("fraction and dt must match the interval shape")
    if quat0.dtype not in (np.float32, np.float64) or any(arg.dtype != quat0.dtype for arg in (quat1, fraction, dt)):
        raise ValueError("expected a common float32 or float64 dtype")
    mask = np.ones(shape, bool) if valid is None else np.asarray(valid).copy()
    if mask.shape != shape or mask.dtype != np.bool_:
        raise ValueError("valid must be a boolean interval mask")
    mask &= np.isfinite(dt) & (dt > 0) & (fraction >= 0) & (fraction <= 1)
    for sample in (quat0, quat1):
        mask &= np.isfinite(sample).all(axis=-1) & (sample != 0).any(axis=-1)

    start, end = _unit(quat0[mask]), _unit(quat1[mask])
    weight = fraction[mask, None]
    delta = _math.quat_mul(end, _math.quat_inv(start))
    pivot = np.argmax(delta != 0, axis=1)
    flip = delta[np.arange(len(delta)), pivot] < 0
    end[flip] *= -1
    delta[flip] *= -1
    delta = _math.normalize(delta)

    sine = np.linalg.norm(delta[:, 1:], axis=1, keepdims=True)
    half = np.arctan2(sine, delta[:, :1])
    small = sine * sine <= np.finfo(start.dtype).eps
    divisor = np.where(small, 1, sine)
    left = np.where(small, 1 - weight, np.sin((1 - weight) * half) / divisor)
    right = np.where(small, weight, np.sin(weight * half) / divisor)
    interp = _math.normalize(left * start + right * end)
    interp = np.where((weight == 0) | (start == end).all(axis=1, keepdims=True), start, interp)
    interp = np.where(weight == 1, end, interp)

    scale = 2 * np.where(small, 1, half / divisor)
    local = _math.quat_mul(_math.quat_inv(start), end)
    with np.errstate(over="ignore"):
        world_rate = delta[:, 1:] * scale / dt[mask, None]
        local_rate = local[:, 1:] * scale / dt[mask, None]
    finite = np.isfinite(world_rate).all(axis=1) & np.isfinite(local_rate).all(axis=1)
    mask[mask] = finite

    def restore(values):
        result = np.zeros((*shape, values.shape[-1]), dtype=quat0.dtype)
        result[mask] = values[finite]
        return result

    return OrientationHistoryView(restore(interp), restore(delta), restore(world_rate), restore(local_rate), mask)
