"""Unilateral XPBD travel limits between two mass centers."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.pbd.shape.pbd_cluster_damping.reference import _centered
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class ClusterDistance(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    center: np.ndarray
    distance: np.ndarray
    gradient: np.ndarray
    effective_inv_mass: np.ndarray
    multiplier: np.ndarray
    reaction_impulse: np.ndarray


def _geometry(position, weights, total, coefficient, mobility):
    environments, pairs, _, particles = weights.shape
    rows = weights.reshape(environments, 2 * pairs, particles)
    center, _ = _centered(position, rows > 0, rows, total.reshape(environments, 2 * pairs, 1))
    center = center.reshape(environments, pairs, 2, 3)
    separation = center[:, :, 1] - center[:, :, 0]
    distance = np.where((total[..., 0] > 0).all(axis=2), norm(separation), 0)
    normal = np.divide(separation, distance[..., None], out=np.zeros_like(separation),
                       where=distance[..., None] > 0)
    gradient = coefficient[..., None] * normal[:, :, None]
    effective = (mobility[:, None] * (gradient * gradient).sum(axis=-1)).sum(axis=-1)
    return center, distance, gradient, effective


def pbd_cluster_distance(timestep, position, velocity, acceleration, mass, membership, fixed, valid,
                         lower, upper, compliance, iterations) -> ClusterDistance:
    """Advance (E,P,3) particles in constraint order, starting with zero multipliers.

    Boolean membership is (E,C,2,P) or shared (C,2,P). Mass and particle
    masks are (E,P); bounds and compliance are (E,C). Positive multipliers
    expand, negative ones contract. Final centers are (E,C,2,3); distance
    gradients (E,C,P,3) include fixed members. Missing pairs and coincident
    centers have zero distance and gradient. Reaction is impulse to supports.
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
    if lower.ndim != 2 or len(lower) != len(position):
        raise ValueError('expected (E,C) limits')
    shape = (*lower.shape, 2, mass.shape[1])
    if membership.dtype != np.bool_ or membership.shape not in (shape, shape[1:]):
        raise ValueError('expected boolean (E,C,2,P) or (C,2,P) membership')
    for field in (lower, upper, compliance):
        if field.dtype != mass.dtype:
            raise TypeError('constraint parameters must match particle precision')
        if field.shape != lower.shape or not np.isfinite(field).all() or np.any(field < 0):
            raise ValueError('expected finite nonnegative per-pair parameters')
    if np.any(lower > upper):
        raise ValueError('distance limits out of order')

    weights = np.where(membership & valid[:, None, None], mass[:, None, None], 0)
    total = weights.sum(axis=-1, keepdims=True)
    fraction = weights / np.where(total > 0, total, 1)
    coefficient = fraction[:, :, 1] - fraction[:, :, 0]
    mobility = np.divide(1, mass, out=np.zeros_like(mass), where=prediction.dynamic)
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(lower)
    reaction = np.zeros_like(position)
    alpha = compliance / (dt * dt)
    for _ in range(iterations):
        for index in range(lower.shape[1]):
            pair = slice(index, index + 1)
            _, distance, gradient, effective = _geometry(
                projected, weights[:, pair], total[:, pair], coefficient[:, pair], mobility)
            previous = multiplier[:, pair]
            trial = distance - effective * previous
            target = np.clip(trial, lower[:, pair], upper[:, pair])
            updated = np.divide(target - trial, effective + alpha[:, pair],
                                out=previous.copy(), where=effective > 0)
            impulse_dt = (updated - previous)[..., None] * gradient[:, 0]
            multiplier[:, pair] = updated
            np.add(projected, mobility[..., None] * impulse_dt, out=projected, where=prediction.dynamic[..., None])
            reaction[prediction.fixed] += impulse_dt[prediction.fixed]

    geometry = _geometry(projected, weights, total, coefficient, mobility)
    speed = pbd_velocity_recovery(dt, prediction.original_position, projected, mobility, valid)
    return ClusterDistance(prediction.predicted_position, projected, speed, *geometry, multiplier, reaction / dt)
