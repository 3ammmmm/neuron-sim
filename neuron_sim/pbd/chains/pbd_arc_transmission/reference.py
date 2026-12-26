"""Compliant transmission across independently enabled polyline sections."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class ArcTransmissionStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    reaction: np.ndarray
    arc_length: np.ndarray


def _topology(paths, dtype):
    edges = [np.stack((path[:-1], path[1:]), axis=1) for path in paths]
    unique, inverse = np.unique(np.sort(np.concatenate(edges), axis=1), axis=0, return_inverse=True)
    counts = np.zeros((len(paths), len(unique)), dtype=dtype)
    section = np.repeat(np.arange(len(paths)), [len(group) for group in edges])
    np.add.at(counts, (section, inverse.ravel()), 1)
    return unique, counts


def _geometry(points, edges, counts, ratio):
    start, end = edges.T
    delta = points[:, end] - points[:, start]
    length = np.hypot.reduce(delta, axis=-1)
    direction = delta / np.where(length > 0, length, 1)[..., None]
    load = (ratio @ counts)[..., None] * direction
    gradient = np.zeros_like(points)
    np.add.at(gradient, (slice(None), start), -load)
    np.add.at(gradient, (slice(None), end), load)
    return length @ counts.T, gradient


def pbd_arc_transmission(timestep, position, velocity, acceleration, inv_mass, ratio, target, compliance,
                         paths, valid, section_valid, constraint_valid, iterations) -> ArcTransmissionStep:
    """Project sum(ratio * arc_length) = target in row order, resetting lambda each step.

    Each of S shared integer paths has shape (C, K_s), with repeated nodes allowed.
    Ratios and section_valid are (E,C,S); target, compliance and constraint_valid
    are (E,C). Disabled sections and those touching padding contribute zero and
    report zero final length. Reaction is the force balancing constraint loads
    at fixed particles. Acceleration is already mass-scaled.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse masses')
    if not len(paths) or any(path.ndim != 2 or path.shape[1] < 2 or path.dtype.kind not in 'iu'
                             or len(path) != len(paths[0]) or np.any(path < 0) or np.any(path >= position.shape[1])
                             for path in paths):
        raise ValueError('expected (C,K) paths of at least two in-range particle indices')
    shape = (len(position), len(paths[0]))
    if (any(field.shape != shape for field in (target, compliance, constraint_valid))
            or ratio.shape != shape + (len(paths),) or section_valid.shape != ratio.shape):
        raise ValueError('expected (E,C) row and (E,C,S) section parameters')
    if (any(field.dtype != position.dtype for field in (ratio, target, compliance))
            or section_valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_):
        raise TypeError('expected matching particle precision and boolean masks')
    enabled = section_valid & constraint_valid[..., None]
    for section, path in enumerate(paths):
        enabled[..., section] &= valid[:, path].all(axis=-1)
    active = enabled.any(axis=-1)
    if (not np.isfinite(ratio[enabled]).all() or not np.isfinite(target[active]).all()
            or not np.isfinite(compliance[active]).all() or np.any(compliance[active] < 0)):
        raise ValueError('expected finite active parameters and nonnegative compliance')

    rows = []
    for row in range(shape[1]):
        env = np.flatnonzero(active[:, row])
        if not env.size:
            continue
        sections = [path[row].astype(np.intp) for path in paths]
        nodes = np.unique(np.concatenate(sections))
        edges, counts = _topology([np.searchsorted(nodes, path) for path in sections], position.dtype)
        factors = np.where(enabled[env, row], ratio[env, row], 0)
        rows.append((row, env, np.ix_(env, nodes), edges, counts, factors, compliance[env, row] / (dt * dt)))

    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(target)
    reaction = np.zeros_like(position)
    weights = np.where(valid, inv_mass, 0)
    for _ in range(iterations):
        for row, env, index, edges, counts, factors, alpha in rows:
            points = projected[index]
            lengths, gradient = _geometry(points, edges, counts, factors)
            response = np.sum(weights[index] * np.sum(gradient**2, axis=-1), axis=1)
            residual = np.sum(factors * lengths, axis=1) - target[env, row] + alpha * multiplier[env, row]
            change = np.zeros_like(response)
            np.divide(-residual, response + alpha, out=change, where=response > 0)
            multiplier[env, row] += change
            load = change[:, None, None] * gradient
            correction = weights[index][..., None] * load
            np.add(points, correction, out=points, where=correction != 0)
            projected[index] = points
            reaction[index] -= np.where(prediction.fixed[index][..., None], load, 0)

    arc_length = np.zeros_like(ratio)
    for row, env, index, edges, counts, _, _ in rows:
        points = projected[index]
        delta = points[:, edges[:, 1]] - points[:, edges[:, 0]]
        arc_length[env, row] = np.where(enabled[env, row], np.hypot.reduce(delta, axis=-1) @ counts.T, 0)
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return ArcTransmissionStep(prediction.predicted_position, projected, recovered, multiplier,
                               reaction / (dt * dt), arc_length)
