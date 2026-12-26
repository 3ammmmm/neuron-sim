"""Batched hard PBD projections in static color order."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_area_step.reference import _area_gradients
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class ColoredStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    solved: np.ndarray


def _groups(colors, families, valid, dynamic, constraint_valid):
    groups = []
    for color in np.unique(colors):
        group = []
        writers = []
        for offset, topology, rest in families:
            ids = np.flatnonzero(colors[offset:offset + len(topology)] == color)
            nodes = topology[ids]
            enabled = constraint_valid[:, offset + ids] & valid[:, nodes].all(axis=-1)
            env, local = np.nonzero(enabled)
            if not len(env):
                continue
            slots = ids[local]
            target = rest[env, slots]
            if not np.all(np.isfinite(target) & (target >= 0)):
                raise ValueError('active constraints require finite nonnegative rest values')
            nodes = topology[slots]
            writable = dynamic[env[:, None], nodes]
            writers.append((env[:, None] * valid.shape[1] + nodes)[writable])
            group.append((env, offset + slots, nodes, target, writable))
        if group:
            keys = np.concatenate(writers)
            if np.unique(keys).size != keys.size:
                raise ValueError(f'conflicting writable particle in color {color}')
            groups.append(group)
    return groups


def _projection(points, weights, target):
    if points.shape[1] == 2:
        delta = points[:, 1] - points[:, 0]
        value = np.hypot.reduce(delta, axis=-1)
        direction = delta / np.where(value > 0, value, 1)[:, None]
        gradients = np.stack((-direction, direction), axis=1)
        response = weights.sum(axis=1)
    else:
        value, gradients = _area_gradients(points)
        response = (weights * np.sum(gradients**2, axis=-1)).sum(axis=1)
    solved = (value > 0) & (response > 0)
    change = np.zeros_like(value)
    np.divide(target - value, response, out=change, where=solved)
    return change, solved, (weights * change[:, None])[..., None] * gradients


def pbd_colored_step(timestep, position, velocity, acceleration, inv_mass, valid,
                     endpoints, rest_length, triangles, rest_area, colors,
                     constraint_valid, iterations) -> ColoredStep:
    """Project edges then faces in storage, ordered by ascending color at runtime.

    Static (D, 2) and (F, 3) indices have distinct vertices per row. Colors
    are nonnegative integers (D+F,), with gaps allowed. Rest arrays are
    (E, D) and (E, F); mask and output states are (E, D+F), edges first.
    Disabled rows and rows touching padding reserve no writes. Fixed vertices
    can be shared. Any active write conflict rejects the batch before rounds,
    even for degenerate geometry. Each group commits from a single snapshot.
    Multipliers sum signed projection increments from zero over this step;
    solved records positive response in the last round (false for zero rounds).
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse mass for valid particles')
    families = []
    count = 0
    for topology, rest, width in ((endpoints, rest_length, 2), (triangles, rest_area, 3)):
        if topology.ndim != 2 or topology.shape[1] != width or topology.dtype.kind not in 'iu':
            raise ValueError('expected integer edge pairs and triangle triples')
        if np.any(topology < 0) or np.any(topology >= position.shape[1]):
            raise ValueError('particle index out of range')
        if np.any(np.diff(np.sort(topology, axis=1), axis=1) == 0):
            raise ValueError('expected distinct vertices per constraint')
        if rest.shape != (len(position), len(topology)) or rest.dtype != position.dtype:
            raise ValueError('expected per-environment rest values in particle precision')
        families.append((count, topology.astype(np.intp, copy=False), rest))
        count += len(topology)
    if colors.shape != (count,) or colors.dtype.kind not in 'iu' or np.any(colors < 0):
        raise ValueError('expected one nonnegative integer color per constraint')
    if constraint_valid.shape != (len(position), count) or constraint_valid.dtype != np.bool_:
        raise ValueError('expected per-environment boolean constraint masks')
    groups = _groups(colors, families, valid, prediction.dynamic, constraint_valid)
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros(constraint_valid.shape, position.dtype)
    solved = np.zeros_like(constraint_valid)
    for _ in range(iterations):
        for group in groups:
            pending = []
            for env, slots, nodes, target, writable in group:
                index = (env[:, None], nodes)
                change, responsive, correction = _projection(projected[index], inv_mass[index], target)
                rows, corners = np.nonzero(writable & responsive[:, None])
                pending.append((env, slots, change, responsive, env[rows], nodes[rows, corners],
                                correction[rows, corners]))
            for env, slots, change, responsive, batch, particles, delta in pending:
                projected[batch, particles] += delta
                multiplier[env, slots] += change
                solved[env, slots] = responsive
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return ColoredStep(prediction.predicted_position, projected, recovered, multiplier, solved)
