"""Signed XPBD gap limits between pairs of weighted particle regions."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class RegionGap(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    gap: np.ndarray
    gradient: np.ndarray
    multiplier: np.ndarray
    support_reaction: np.ndarray
    no_response: np.ndarray


def pbd_region_gap(timestep, position, velocity, acceleration, inv_mass, weights, direction,
                   lower, upper, compliance, valid, iterations) -> RegionGap:
    """Project (E,P,3) particles with mass-scaled acceleration and (E,P) mobility.

    Normalize (E,R,2,P) weights over valid nodes separately for each group.
    Gap is centroid 1 minus centroid 0 along the step's (E,R,3) unit direction.
    Limits and compliance are (E,R). Jacobi multipliers are positive for lower
    limits and negative for upper limits. Empty pairs have zero gradient and
    gap. Fixed nodes contribute to measurement and report support force.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse masses')
    if weights.ndim != 4 or len(weights) != len(position) or weights.shape[2:] != (2, position.shape[1]):
        raise ValueError('expected (E,R,2,P) weights')
    shape = weights.shape[:2]
    if direction.shape != (*shape, 3) or any(field.shape != shape for field in (lower, upper, compliance)):
        raise ValueError('expected (E,R,3) directions and (E,R) limits and compliance')
    if any(field.dtype != dtype for field in (weights, direction, lower, upper, compliance)):
        raise TypeError('region data must match particle precision')

    normalized = np.where(valid[:, None, None, :], weights, 0)
    if not np.isfinite(normalized).all() or np.any(normalized < 0):
        raise ValueError('expected finite nonnegative weights')
    totals = normalized.sum(axis=-1)
    occupied = (totals > 0).all(axis=-1)
    normalized /= np.where(totals > 0, totals, 1)[..., None]
    axis = np.where(occupied[..., None], direction, 0)
    if (not np.isfinite(axis).all()
            or np.any(abs(np.linalg.norm(axis[occupied], axis=-1) - 1) > 3 * np.finfo(dtype).eps)):
        raise ValueError('expected unit directions')
    if (any(not np.isfinite(field[occupied]).all() for field in (lower, upper, compliance))
            or np.any(lower[occupied] > upper[occupied]) or np.any(compliance[occupied] < 0)):
        raise ValueError('expected finite ordered limits and finite nonnegative compliance')

    coefficient = normalized[:, :, 1] - normalized[:, :, 0]
    gradient = coefficient[..., None] * axis[:, :, None, :]
    mobility = np.where(prediction.dynamic, inv_mass, 0)
    response = np.sum(mobility[:, None, :] * np.sum(gradient**2, axis=-1), axis=-1)
    solve = response > 0
    denominator = response[solve] + compliance[solve] / (dt * dt)
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(lower)
    for _ in range(iterations):
        gap = np.einsum('erpi,epi->er', gradient, projected)
        free = gap[solve] - response[solve] * multiplier[solve]
        updated = (np.clip(free, lower[solve], upper[solve]) - free) / denominator
        delta = np.zeros_like(multiplier)
        delta[solve] = updated - multiplier[solve]
        multiplier[solve] = updated
        correction = mobility[..., None] * np.einsum('erpi,er->epi', gradient, delta)
        np.add(projected, correction, out=projected, where=correction != 0)

    gap = np.einsum('erpi,epi->er', gradient, projected)
    reaction = np.zeros_like(position)
    reaction[prediction.fixed] = -np.einsum('erpi,er->epi', gradient, multiplier)[prediction.fixed] / (dt * dt)
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return RegionGap(prediction.predicted_position, projected, recovered, gap, gradient, multiplier, reaction, ~solve)
