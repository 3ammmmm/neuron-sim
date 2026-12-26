"""Simultaneous shape recovery for overlapping particle clusters."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.shape.pbd_shape_matching.reference import _rotation
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class OverlapStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


def pbd_overlap_clusters(timestep, position, velocity, acceleration, mass, rest_position,
                         membership, member_weight, compliance, fixed, valid, iterations) -> OverlapStep:
    """Fit shared (C,P) clusters and project (E,P,3) particles once per round.

    Valid members, including anchors, fit by mass only. Nonnegative (C,P) or
    (E,C,P) weights blend goals only. Rank below two excludes a fit; the
    quaternion solve permits planar fits but never reflections. Each dynamic
    node has scalar (E,P) compliance and a vector XPBD multiplier, reset when
    its contributing cluster set changes. Acceleration is already mass-scaled.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dtype = position.dtype
    if position.ndim != 3 or position.shape[-1] != 3 or rest_position.shape != position.shape:
        raise ValueError('expected matching (E,P,3) positions')
    if any(array.dtype != dtype for array in (rest_position, mass, member_weight, compliance)):
        raise TypeError('expected matching particle precision')
    if mass.shape != position.shape[:2] or compliance.shape != mass.shape:
        raise ValueError('expected (E,P) mass and compliance')
    if any(mask.shape != mass.shape or mask.dtype != np.bool_ for mask in (fixed, valid)):
        raise ValueError('expected boolean (E,P) masks')
    if membership.ndim != 2 or membership.shape[1] != mass.shape[1] or membership.dtype != np.bool_:
        raise ValueError('expected boolean (C,P) membership')
    members = valid[:, None] & membership
    if member_weight.shape not in (membership.shape, members.shape):
        raise ValueError('expected (C,P) or (E,C,P) member weights')
    blend = np.where(members, member_weight, 0)
    if np.any(~np.isfinite(blend) | (blend < 0)) or np.any(valid & (~np.isfinite(compliance) | (compliance < 0))):
        raise ValueError('expected finite nonnegative weights and compliance')
    if np.any(valid & (~np.isfinite(mass) | (mass <= 0))):
        raise ValueError('valid nodes require finite positive mass')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')

    mobility = (~fixed).astype(dtype)
    prediction = pbd_predict(dt, position, velocity, mobility, acceleration, (0, 0, 0), valid)
    projected = prediction.predicted_position.copy()
    inverse = np.divide(1, mass, out=np.zeros_like(mass), where=prediction.dynamic)[..., None]
    alpha = np.where(prediction.dynamic, compliance, 0)[..., None] / (dt * dt)
    multiplier = np.zeros_like(position)
    previous = np.zeros_like(members)
    fit = np.where(members, mass[:, None], 0)
    total = fit.sum(axis=-1, keepdims=True)
    fit /= np.where(total > 0, total, 1)
    rest = np.where(valid[..., None], rest_position, 0)
    offsets = rest[:, None] - (fit @ rest)[:, :, None]
    weighted = fit[..., None] * offsets
    enough = members.sum(axis=-1) >= 3
    for _ in range(iterations):
        center = fit @ projected
        relative = projected[:, None] - center[:, :, None]
        moment = relative.swapaxes(-1, -2) @ weighted
        scale = np.max(np.abs(moment), axis=(-2, -1), keepdims=True)
        moment /= np.where(scale > 0, scale, 1)
        minors = np.cross(moment, np.roll(moment, 1, axis=-2))
        solvable = enough & (np.max(np.abs(minors), axis=(-2, -1)) > np.finfo(dtype).eps)
        rotation = _rotation(moment, 5)
        goals = center[:, :, None] + offsets @ rotation.swapaxes(-1, -2)
        active = solvable[..., None] & (blend > 0) & prediction.dynamic[:, None]
        weights = np.where(active, blend, 0)
        denominator = weights.sum(axis=1)[..., None]
        target = (weights[..., None] * goals).sum(axis=1) / np.where(denominator > 0, denominator, 1)

        multiplier[np.any(active != previous, axis=1)] = 0
        previous = active
        delta = np.divide(target - projected - alpha * multiplier, inverse + alpha,
                          out=np.zeros_like(projected), where=denominator > 0)
        multiplier += delta
        np.add(projected, inverse * delta, out=projected, where=denominator > 0)
    recovered = pbd_velocity_recovery(dt, position, projected, mobility, valid)
    return OverlapStep(prediction.predicted_position, projected, recovered, multiplier)
