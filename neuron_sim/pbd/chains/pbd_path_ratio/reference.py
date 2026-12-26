"""Compliant linear coupling of two polyline lengths."""

import numpy as np

from neuron_sim.pbd.core.pbd_compliant_step.reference import CompliantStep
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


def _segments(first, second, ratio):
    paths = (first, second)
    edges = np.concatenate([np.column_stack((path[:-1], path[1:])) for path in paths])
    edges, inverse = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    left, right = np.split(inverse.ravel(), [len(first) - 1])
    counts = np.array([np.bincount(ids, minlength=len(edges)) for ids in (left, right)], dtype=ratio.dtype)
    return edges, counts[0] - ratio[:, None] * counts[1]


def _geometry(points, edges, coefficients):
    """Return weighted length and its gradient on unique particles."""
    start, end = edges.T
    delta = points[:, end] - points[:, start]
    length = np.hypot.reduce(delta, axis=-1)
    direction = delta / np.where(length > 0, length, 1)[..., None]
    contribution = coefficients[..., None] * direction
    gradient = np.zeros_like(points)
    np.add.at(gradient, (slice(None), start), -contribution)
    np.add.at(gradient, (slice(None), end), contribution)
    return np.sum(coefficients * length, axis=1), gradient


def pbd_path_ratio(timestep, position, velocity, acceleration, inv_mass, ratio, offset, compliance,
                   path_a, path_b, valid, constraint_valid, iterations) -> CompliantStep:
    """Project length(A) - ratio * length(B) - offset in row order each round.

    Shared integer paths (C,A) and (C,B) may repeat particles. Zero-length
    segments contribute zero direction. Parameters and multipliers are (E,C);
    disabled rows, paths touching padding and zero responses skip updates.
    Acceleration is mass-scaled. Each step predicts once and starts at zero lambda.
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
    for path in (path_a, path_b):
        if (path.ndim != 2 or path.shape[1] < 2 or path.dtype.kind not in 'iu'
                or np.any(path < 0) or np.any(path >= position.shape[1])):
            raise ValueError('expected paths of at least two in-range particle indices')
    shape = (len(position), len(path_a))
    parameters = (ratio, offset, compliance)
    if len(path_b) != len(path_a) or any(array.shape != shape for array in (*parameters, constraint_valid)):
        raise ValueError('expected paired paths and (E,C) parameters')
    if constraint_valid.dtype != np.bool_ or any(array.dtype != position.dtype for array in parameters):
        raise TypeError('expected boolean mask and parameters matching particle precision')
    active = constraint_valid & valid[:, path_a].all(axis=2) & valid[:, path_b].all(axis=2)
    if any(not np.isfinite(array[active]).all() for array in parameters) or np.any(compliance[active] < 0):
        raise ValueError('active parameters must be finite with nonnegative compliance')

    rows = []
    for row, (first, second) in enumerate(zip(path_a, path_b, strict=True)):
        env = np.flatnonzero(active[:, row])
        if not env.size:
            continue
        nodes, local = np.unique(np.concatenate((first.astype(np.intp), second.astype(np.intp))), return_inverse=True)
        edges, coefficients = _segments(local[:len(first)], local[len(first):], ratio[env, row])
        rows.append((row, env, np.ix_(env, nodes), edges, coefficients, compliance[env, row] / (dt * dt)))

    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(compliance)
    for _ in range(iterations):
        for row, env, index, edges, coefficients, alpha in rows:
            points = projected[index]
            weights = inv_mass[index]
            value, gradient = _geometry(points, edges, coefficients)
            response = np.sum(weights * np.sum(gradient * gradient, axis=-1), axis=1)
            residual = value - offset[env, row] + alpha * multiplier[env, row]
            change = np.zeros_like(response)
            np.divide(-residual, response + alpha, out=change, where=response > 0)
            multiplier[env, row] += change
            correction = (weights * change[:, None])[..., None] * gradient
            np.add(points, correction, out=points, where=correction != 0)
            projected[index] = points
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return CompliantStep(prediction.predicted_position, projected, recovered, multiplier)
