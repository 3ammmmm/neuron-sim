"""Batched PBD step with unilateral compression and stretch limits."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_distance.reference import pbd_distance
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_gather_corrections
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class StrainLimitStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def pbd_strain_limit(timestep, position, velocity, acceleration, inv_mass, rest_length,
                     compression, stretch, endpoints, valid, constraint_valid, iterations) -> StrainLimitStep:
    """Limit each edge to rest_length * [1 - compression, 1 + stretch].

    Shared endpoints (C, 2) index particles (E, P, 3). Lengths, fractional
    allowances and edge validity are (E, C). Each round sums all violations
    from one snapshot. Coincident ends have no projection direction.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoint pairs')
    if np.any(endpoints < 0) or np.any(endpoints >= position.shape[1]):
        raise ValueError('particle index out of range')
    shape = (len(position), len(endpoints))
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected per-edge boolean validity')
    enabled = constraint_valid & valid[:, endpoints].all(axis=-1)
    for field in (rest_length, compression, stretch):
        if field.shape != shape:
            raise ValueError('expected per-edge lengths and strain allowances')
        if field.dtype != position.dtype:
            raise TypeError('edge parameters must match particle precision')
        values = field[enabled]
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('enabled edges require finite nonnegative parameters')
    if np.any(compression[enabled] > 1):
        raise ValueError('compression cannot exceed one')

    lower = np.zeros_like(rest_length)
    upper = np.zeros_like(rest_length)
    lower[enabled] = rest_length[enabled] * (1 - compression[enabled])
    upper[enabled] = rest_length[enabled] * (1 + stretch[enabled])
    weights = np.where(valid, inv_mass, 0)
    projected = prediction.predicted_position.copy()
    first, second = endpoints.T
    for _ in range(iterations):
        length = np.hypot.reduce(projected[:, second] - projected[:, first], axis=-1)
        violated = enabled & ((length < lower) | (length > upper))
        target = np.where(length < lower, lower, upper)
        corrections = pbd_distance(endpoints, projected, weights, target, violated)
        total, _ = pbd_gather_corrections(endpoints, weights, *corrections)
        np.add(projected, total, out=projected, where=total != 0)
    recovered = pbd_velocity_recovery(dt, prediction.original_position, projected, inv_mass, valid)
    return StrainLimitStep(prediction.predicted_position, projected, recovered)
