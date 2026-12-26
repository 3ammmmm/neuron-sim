"""Sequential XPBD projection of total polyline lengths."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class CurveLengthStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


def _curve_geometry(points, weights, path):
    """Measure a path over local particles; repeat the first index to close it."""
    delta = np.diff(points[:, path], axis=1)
    length = norm(delta)
    tangent = np.zeros_like(delta)
    np.divide(delta, length[..., None], out=tangent, where=length[..., None] > 0)
    gradient = np.zeros_like(points)
    np.subtract.at(gradient, (slice(None), path[:-1]), tangent)
    np.add.at(gradient, (slice(None), path[1:]), tangent)
    response = np.sum(weights * np.sum(gradient * gradient, axis=-1), axis=1)
    return length.sum(axis=1), gradient, response


def run(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance,
        chains, closed, valid, constraint_valid, iterations) -> CurveLengthStep:
    """Advance (E, P, 3) particles with per-particle acceleration and (E, P) weights/masks.

    Each of C shared chains lists particle indices in traversal order. Boolean
    closed (C,) adds the return edge. Targets, compliance, enable bits and
    multipliers are (E, C). Padding disables the entire incident chain.
    Each chain reads the positions committed by the preceding chain.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    shape = (len(position), len(chains))
    closed = np.asarray(closed)
    if closed.shape != (len(chains),) or closed.dtype != np.bool_:
        raise ValueError('expected a boolean closed flag per chain')
    if any(array.shape != shape for array in (rest_length, compliance, constraint_valid)):
        raise ValueError('expected (E, C) constraint arrays')
    if constraint_valid.dtype != np.bool_:
        raise ValueError('expected boolean constraint validity')
    if rest_length.dtype != position.dtype or compliance.dtype != position.dtype:
        raise TypeError('constraint parameters must match particle precision')

    constraints = []
    for column, chain in enumerate(chains):
        chain = np.asarray(chain)
        if chain.ndim != 1 or chain.size < 2 or chain.dtype.kind not in 'iu':
            raise ValueError('expected at least two integer indices per chain')
        if np.any(chain < 0) or np.any(chain >= position.shape[1]):
            raise ValueError('particle index out of range')
        nodes, path = np.unique(chain, return_inverse=True)
        if closed[column]:
            path = np.append(path, path[0])
        active = constraint_valid[:, column] & valid[:, nodes].all(axis=1)
        target = rest_length[active, column]
        softness = compliance[active, column]
        for values in (target, softness):
            if not np.all(np.isfinite(values) & (values >= 0)):
                raise ValueError('active targets and compliance must be finite and nonnegative')
        index = np.ix_(active, nodes)
        constraints.append((index, path, inv_mass[index], target, softness / (dt * dt), (active, column)))

    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(rest_length)
    for _ in range(iterations):
        for index, path, weights, target, alpha, slot in constraints:
            points = projected[index]
            length, gradient, response = _curve_geometry(points, weights, path)
            change = np.zeros_like(target)
            np.divide(target - length - alpha * multiplier[slot], response + alpha,
                      out=change, where=response > 0)
            multiplier[slot] += change
            scale = weights * change[:, None]
            np.add(points, scale[..., None] * gradient, out=points, where=scale[..., None] != 0)
            projected[index] = points
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return CurveLengthStep(prediction.predicted_position, projected, recovered, multiplier)
