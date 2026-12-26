"""One signed volume constraint with moving mean-vertex caps."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.loads.cloth_pressure.reference import _chambers
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.shape.pbd_surface_volume.reference import _surface_geometry
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class OpenChamberStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    volume: np.ndarray
    gradient: np.ndarray
    active: np.ndarray


def _close(triangles, rings, particles):
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu'
            or np.any(triangles < 0) or np.any(triangles >= particles)):
        raise ValueError('expected particle triangles (F, 3)')
    nodes, inverse = np.unique(triangles, return_inverse=True)
    faces = [inverse.reshape(triangles.shape)]
    loops = []
    used = np.zeros(len(nodes), bool)
    for ring in rings:
        ring = np.asarray(ring)
        if ring.ndim != 1:
            raise ValueError('expected a one-dimensional ring')
        if not ring.size:
            continue
        if (ring.dtype.kind not in 'iu' or len(ring) < 3 or np.unique(ring).size != ring.size
                or not np.isin(ring, nodes).all()):
            raise ValueError('expected a simple boundary loop of at least three mesh vertices')
        loop = np.searchsorted(nodes, ring)
        if used[loop].any():
            raise ValueError('boundary loops must be disjoint')
        used[loop] = True
        center = np.full_like(loop, len(nodes) + len(loops))
        faces.append(np.column_stack((np.roll(loop, -1), loop, center)))
        loops.append(loop)
    closed = np.concatenate(faces)
    _, anchors = _chambers(closed)
    if len(anchors) != 1:
        raise ValueError('expected one connected chamber')
    return nodes, closed, loops


def _geometry(points, faces, loops):
    local = points - points[:, :1]
    centers = [local[:, loop].mean(axis=1, keepdims=True) for loop in loops]
    volume, extended = _surface_geometry(np.concatenate([local, *centers], axis=1), faces)
    count = points.shape[1]
    gradient = extended[:, :count]
    for index, loop in enumerate(loops):
        gradient[:, loop] += extended[:, count + index, None] / len(loop)
    return volume, gradient


def pbd_open_chamber(timestep, position, velocity, acceleration, inv_mass, rest_volume, compliance,
                     triangles, rings, valid, constraint_valid, iterations) -> OpenChamberStep:
    """Project one chamber per environment, returning final signed volume and real-node gradient.

    Particle vectors (E,P,3) include mass-scaled acceleration. Weights and
    validity are (E,P); targets, compliance, enable bits and multipliers are (E,).
    Shared rings follow the incident triangles' boundary direction, without a
    repeated endpoint. Empty rings are ignored; the capped mesh must be closed.
    Disabled or incomplete chambers retain free prediction and zero diagnostics.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if (rest_volume.shape != (len(position),) or compliance.shape != rest_volume.shape
            or constraint_valid.shape != rest_volume.shape or constraint_valid.dtype != np.bool_):
        raise ValueError('expected (E,) chamber parameters and boolean enable bits')
    if rest_volume.dtype != position.dtype or compliance.dtype != position.dtype:
        raise TypeError('chamber parameters must match particle precision')
    nodes, faces, loops = _close(triangles, rings, position.shape[1])
    active = constraint_valid & valid[:, nodes].all(axis=1)
    target = rest_volume[active]
    softness = compliance[active]
    if not (np.isfinite(target).all() and np.isfinite(softness).all() and (softness >= 0).all()):
        raise ValueError('expected finite signed volume and finite nonnegative compliance')
    alpha = softness / (dt * dt)
    projected = prediction.predicted_position.copy()
    index = np.ix_(active, nodes)
    points = projected[index]
    weights = inv_mass[index]
    total = np.zeros_like(target)
    current, derivative = _geometry(points, faces, loops)
    for _ in range(iterations):
        response = np.sum(weights * np.sum(derivative**2, axis=-1), axis=1)
        change = np.zeros_like(total)
        np.divide(target - current - alpha * total, response + alpha, out=change, where=response > 0)
        total += change
        scale = (weights * change[:, None])[..., None]
        np.add(points, scale * derivative, out=points, where=scale != 0)
        current, derivative = _geometry(points, faces, loops)
    projected[index] = points
    volume = np.zeros_like(rest_volume)
    gradient = np.zeros_like(position)
    multiplier = np.zeros_like(rest_volume)
    volume[active], gradient[index], multiplier[active] = current, derivative, total
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return OpenChamberStep(prediction.predicted_position, projected, recovered, multiplier, volume, gradient, active)
