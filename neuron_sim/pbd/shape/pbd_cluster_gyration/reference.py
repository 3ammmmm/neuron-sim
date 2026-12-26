"""Compliant interval constraints on mass-weighted squared gyration radii."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.shape.pbd_cluster_damping.reference import _centered
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class ClusterGyration(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    center: np.ndarray
    radius_squared: np.ndarray
    gradient: np.ndarray
    multiplier: np.ndarray
    reaction_impulse: np.ndarray


def _moments(position, weights):
    total = weights.sum(axis=2, keepdims=True)
    center, offset = _centered(position, weights > 0, weights, total)
    fraction = weights / np.where(total > 0, total, 1)
    radius_squared = (fraction * (offset * offset).sum(axis=-1)).sum(axis=2)
    return center, radius_squared, 2 * fraction[..., None] * offset


def pbd_cluster_gyration(timestep, position, velocity, acceleration, mass, membership, fixed, valid,
                         lower, upper, compliance, iterations) -> ClusterGyration:
    """Advance (E,P,3) particles, visiting shared (C,P) clusters in row order.

    Mass and boolean masks are (E,P); bounds on squared radius and compliance
    are (E,C). Fixed particles contribute mass but have zero mobility. Return
    final centers (E,C,3), squared radii (E,C) and their gradients (E,C,P,3).
    Signed multipliers start at zero (positive for expansion). Reaction is
    the accumulated impulse transferred to each support, not a force.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if mass.shape != position.shape[:2] or fixed.shape != mass.shape or fixed.dtype != np.bool_:
        raise ValueError('expected per-particle mass and boolean fixed mask')
    if mass.dtype != position.dtype:
        raise TypeError('mass must match particle precision')
    prediction = pbd_predict(dt, position, velocity, (~fixed).astype(mass.dtype), acceleration, (0, 0, 0), valid)
    if not np.isfinite(mass[valid]).all() or np.any(mass[valid] <= 0):
        raise ValueError('valid particles require finite positive mass')
    if membership.ndim != 2 or membership.shape[1] != mass.shape[1] or membership.dtype != np.bool_:
        raise ValueError('expected shared boolean cluster membership')
    for field in (lower, upper, compliance):
        if field.shape != (len(position), len(membership)) or not np.isfinite(field).all() or np.any(field < 0):
            raise ValueError('expected finite nonnegative per-cluster parameters')
        if field.dtype != mass.dtype:
            raise TypeError('cluster parameters must match particle precision')
    if np.any(lower > upper):
        raise ValueError('squared radius bounds out of order')

    weights = np.where(valid[:, None] & membership, mass[:, None], 0)
    mobility = np.divide(1, mass, out=np.zeros_like(mass), where=prediction.dynamic)
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(lower)
    reaction = np.zeros_like(position)
    alpha = compliance / (dt * dt)
    for _ in range(iterations):
        for cluster in range(len(membership)):
            _, squared, gradient = _moments(projected, weights[:, cluster:cluster + 1])
            direction = gradient[:, 0]
            effective = (mobility * (direction * direction).sum(axis=-1)).sum(axis=1)
            previous = multiplier[:, cluster]
            trial = squared[:, 0] - effective * previous
            target = np.clip(trial, lower[:, cluster], upper[:, cluster])
            updated = np.divide(target - trial, effective + alpha[:, cluster],
                                out=previous.copy(), where=effective > 0)
            correction = (updated - previous)[:, None, None] * direction
            multiplier[:, cluster] = updated
            np.add(projected, mobility[..., None] * correction, out=projected, where=prediction.dynamic[..., None])
            reaction[prediction.fixed] += correction[prediction.fixed]

    center, squared, gradient = _moments(projected, weights)
    speed = pbd_velocity_recovery(dt, prediction.original_position, projected, mobility, valid)
    return ClusterGyration(prediction.predicted_position, projected, speed, center, squared, gradient,
                           multiplier, reaction / dt)
