"""Sequential upper-length projection for batched cables."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_node_step import reference as cable_node_step
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class CableTensionLimit(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    tension: np.ndarray
    reaction: np.ndarray


def run(position, velocity, inv_mass, edges, max_length, external_force, dt, iterations) -> CableTensionLimit:
    """Predict (E, N, 3) states and sweep static (C, 2) edges in input order.

    Inverse masses and limits broadcast to (E, N) and (E, C). Zero inverse
    mass fixes position and yields zero velocity. Tension is the per-step
    accumulated multiplier divided by dt squared. Only the total is clamped:
    a later sweep may release tension. Reaction balances external load and
    each signed projection in the direction at the time it was applied.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (nenv, nnode, 3) states')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise ValueError('expected matching float32 or float64 states')
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer (nedge, 2) edges')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise ValueError('node index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar dt')
    weights = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), position.shape[:2])
    limits = np.broadcast_to(np.asarray(max_length, dtype=dtype), (len(position), len(edges)))
    for values in (weights, limits):
        if not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError('expected finite nonnegative inverse masses and length limits')

    force = np.broadcast_to(np.asarray(external_force, dtype=dtype), position.shape)
    fixed = weights == 0
    predicted = cable_node_step.run(position, velocity, force, weights, 0, dt, True, fixed).position
    projected = predicted.copy()
    multiplier = np.zeros_like(limits)
    load = np.zeros_like(position)
    for _ in range(iterations):
        for edge, (start, end) in enumerate(edges):
            length, direction = _normalize(projected[:, end] - projected[:, start])
            total = weights[:, start] + weights[:, end]
            change = np.divide(length - limits[:, edge], total, out=np.zeros_like(length), where=total > 0)
            previous = multiplier[:, edge]
            updated = np.maximum(0, previous + change)
            increment = updated - previous
            multiplier[:, edge] = updated
            correction = increment[:, None] * direction
            projected[:, start] += weights[:, start, None] * correction
            projected[:, end] -= weights[:, end, None] * correction
            load[:, start] += correction
            load[:, end] -= correction

    recovered = pbd_velocity_recovery(dt, position, projected, weights, np.ones_like(fixed))
    dt_squared = dt * dt
    reaction = np.where(fixed[..., None], -force - load / dt_squared, 0)
    return CableTensionLimit(predicted, projected, recovered, multiplier / dt_squared, reaction)
