"""Fixed-capacity, variable-length open chains with unilateral XPBD tension."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.chains.pbd_curve_length.reference import _curve_geometry
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class ReelChainStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    available_length: np.ndarray
    end_segment: np.ndarray
    rest_length: np.ndarray
    multiplier: np.ndarray
    actual_change: np.ndarray
    drive_work: np.ndarray


def pbd_reel_chain(timestep, position, velocity, acceleration, inv_mass, chains, segment_length,
                   available_length, reel_speed, min_length, max_length, compliance, valid,
                   constraint_valid, iterations) -> ReelChainStep:
    """Advance (E,P,3) particles and (E,C) reels. Positive speed pays out.

    Shared chains (C,S+1) run from the persistent tip toward the reel. Fill
    positive (C,S) capacities in order. A partial segment uses both nodes
    with a shortened reference; an exact boundary belongs to the full edge
    on its left (zero length: end_segment = -1). Inactive suffix nodes may
    move freely or participate in other chains. Disabled reels freeze their
    length; invalid prefix particles suppress projection, not reel motion.

    Only available_length carries reel history. Rebuild references every
    step and cold-start multipliers, including after migration, reference
    changes, slack or invalidation. For total length minus available length
    <= 0, lambda <= 0. Settle once at final tension -lambda/dt²; shortening
    under load does positive work on the chain.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse masses')
    if (chains.ndim != 2 or chains.shape[1] < 2 or chains.dtype.kind not in 'iu'
            or np.any(chains < 0) or np.any(chains >= position.shape[1])):
        raise ValueError('expected chains of at least two in-range particle indices')
    shape = (len(position), len(chains))
    parameters = (available_length, reel_speed, min_length, max_length, compliance)
    if segment_length.shape != chains[:, 1:].shape or any(
            array.shape != shape for array in (*parameters, constraint_valid)):
        raise ValueError('expected (C,S) capacities and (E,C) reel arrays')
    if constraint_valid.dtype != np.bool_ or any(
            array.dtype != position.dtype for array in (*parameters, segment_length)):
        raise TypeError('expected boolean mask and lengths, speed and compliance matching particle precision')
    if not np.all(np.isfinite(segment_length) & (segment_length > 0)):
        raise ValueError('expected finite positive segment lengths')
    ends = np.cumsum(segment_length, axis=1)
    if not np.all((0 <= min_length) & (min_length <= available_length) & (available_length <= max_length)
                  & (max_length <= ends[:, -1]) & np.isfinite(max_length)):
        raise ValueError('expected ordered lengths within capacity')
    if not np.all(np.isfinite(reel_speed[constraint_valid]) & np.isfinite(compliance[constraint_valid])
                  & (compliance[constraint_valid] >= 0)):
        raise ValueError('expected finite speed and finite nonnegative compliance')

    speed = np.where(constraint_valid, reel_speed, 0)
    length = np.clip(available_length + dt * speed, min_length, max_length)
    change = length - available_length
    starts = np.zeros_like(ends)
    starts[:, 1:] = ends[:, :-1]
    rest = np.where(length[..., None] >= ends, segment_length, np.maximum(length[..., None] - starts, 0))
    terminal = np.count_nonzero(rest > 0, axis=2) - 1

    rows = []
    for column, chain in enumerate(chains):
        for last in np.unique(terminal[:, column]):
            if last < 0:
                continue
            nodes, path = np.unique(chain[:last + 2], return_inverse=True)
            active = constraint_valid[:, column] & (terminal[:, column] == last) & valid[:, nodes].all(axis=1)
            if not active.any():
                continue
            index = np.ix_(active, nodes)
            slot = (active, column)
            rows.append((slot, index, path, inv_mass[index], compliance[slot] / (dt * dt)))

    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(length)
    for _ in range(iterations):
        for slot, index, path, weights, alpha in rows:
            points = projected[index]
            distance, gradient, response = _curve_geometry(points, weights, path)
            old = multiplier[slot]
            delta = np.zeros_like(old)
            np.divide(length[slot] - distance - alpha * old, response + alpha, out=delta, where=response > 0)
            updated = np.minimum(old + delta, 0)
            multiplier[slot] = updated
            scale = weights * (updated - old)[:, None]
            np.add(points, scale[..., None] * gradient, out=points, where=scale[..., None] != 0)
            projected[index] = points
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    work = np.zeros_like(length)
    np.divide(multiplier * change, dt * dt, out=work, where=(multiplier != 0) & (change != 0))
    return ReelChainStep(prediction.predicted_position, projected, recovered, length, terminal, rest,
                         multiplier, change, work)
