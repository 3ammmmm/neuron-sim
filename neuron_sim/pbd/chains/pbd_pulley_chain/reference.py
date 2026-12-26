"""Unilateral XPBD projection along prescribed pulley paths."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class PulleyChainStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    reaction: np.ndarray
    segment_length: np.ndarray


def _geometry(points, path, ratio):
    delta = np.diff(points[:, path], axis=1)
    length = np.hypot.reduce(delta, axis=-1)
    tangent = delta / np.where(length > 0, length, 1)[..., None]
    load = ratio[..., None] * tangent
    gradient = np.zeros_like(points)
    np.add.at(gradient, (slice(None), path[:-1]), -load)
    np.add.at(gradient, (slice(None), path[1:]), load)
    return np.sum(ratio * length, axis=1), gradient, load


def pbd_pulley_chain(timestep, position, velocity, acceleration, inv_mass, ratio, rest_length, compliance,
                     paths, valid, constraint_valid, iterations) -> PulleyChainStep:
    """Limit each weighted length to rest_length, updating rows sequentially.

    Shared paths (C,S+1) may repeat nodes. Ratios (E,C,S), rest lengths and
    compliance (E,C) are nonnegative. Acceleration is already mass-scaled.
    Invalid nodes disable the entire row. Multipliers start at zero and are
    nonpositive. Reaction (E,C,S,3) is the accumulated force on each segment's
    start node; its end receives the opposite force. Collapsed segments have
    zero direction. Final segment lengths are unweighted, zero on disabled rows.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse masses')
    if (paths.ndim != 2 or paths.shape[1] < 2 or paths.dtype.kind not in 'iu'
            or np.any(paths < 0) or np.any(paths >= position.shape[1])):
        raise ValueError('expected paths with at least two in-range node indices')
    shape = (len(position), len(paths))
    if (any(field.shape != shape for field in (rest_length, compliance, constraint_valid))
            or ratio.shape != shape + (paths.shape[1] - 1,)):
        raise ValueError('expected (E,C) row and (E,C,S) segment parameters')
    parameters = (ratio, rest_length, compliance)
    if constraint_valid.dtype != np.bool_ or any(field.dtype != position.dtype for field in parameters):
        raise TypeError('expected boolean mask and parameters matching particle precision')
    active = constraint_valid & valid[:, paths].all(axis=-1)
    for field in parameters:
        values = field[active]
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('expected finite nonnegative active parameters')

    rows = []
    for row, path in enumerate(paths):
        env = np.flatnonzero(active[:, row])
        if env.size:
            nodes, local = np.unique(path, return_inverse=True)
            rows.append((row, env, np.ix_(env, nodes), local, ratio[env, row], compliance[env, row] / (dt * dt)))

    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(rest_length)
    reaction = np.zeros(ratio.shape + (3,), dtype=position.dtype)
    for _ in range(iterations):
        for row, env, index, local, factors, alpha in rows:
            points = projected[index]
            length, gradient, load = _geometry(points, local, factors)
            weights = inv_mass[index]
            response = np.sum(weights * np.sum(gradient**2, axis=-1), axis=1)
            old = multiplier[env, row]
            residual = length - rest_length[env, row] + alpha * old
            change = np.zeros_like(old)
            np.divide(-residual, response + alpha, out=change, where=response > 0)
            change = np.minimum(change, -old)
            multiplier[env, row] = old + change
            correction = (weights * change[:, None])[..., None] * gradient
            np.add(points, correction, out=points, where=correction != 0)
            projected[index] = points
            reaction[env, row] -= change[:, None, None] * load

    segment_length = np.zeros_like(ratio)
    for row, env, index, local, _, _ in rows:
        delta = np.diff(projected[index][:, local], axis=1)
        segment_length[env, row] = np.hypot.reduce(delta, axis=-1)
    velocity = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return PulleyChainStep(prediction.predicted_position, projected, velocity, multiplier,
                           reaction / (dt * dt), segment_length)
