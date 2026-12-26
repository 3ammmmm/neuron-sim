"""Normal one-ring smoothing with independent signed-volume restoration."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.shape.pbd_surface_volume.reference import _surface_geometry
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class VolumeSmoothingStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    volume: np.ndarray
    correction: np.ndarray


def _smooth_shell(points, faces, weights, target, alpha, iterations):
    source = faces.ravel()
    neighbor = np.roll(faces, -1, axis=1).ravel()
    edges = source * points.shape[1] + neighbor
    reverse = neighbor * points.shape[1] + source
    if len(np.unique(edges)) != len(edges) or not np.array_equal(np.sort(edges), np.sort(reverse)):
        return np.zeros_like(target), np.zeros_like(target)

    degree = np.bincount(source).astype(points.dtype)
    multiplier = np.zeros_like(weights)
    correction = np.zeros_like(target)
    volume, gradient = _surface_geometry(points, faces)
    for _ in range(iterations):
        laplacian = np.zeros_like(points)
        np.add.at(laplacian, (slice(None), source), points[:, neighbor] - points[:, source])
        laplacian /= degree[:, None]
        length = np.linalg.norm(gradient, axis=-1)
        normal = gradient / np.where(length > 0, length, 1)[..., None]
        curvature = np.sum(laplacian * normal, axis=-1)
        change = np.zeros_like(weights)
        np.divide(curvature / 4 - alpha * multiplier, weights + alpha, out=change,
                  where=(weights > 0) & (length > 0))
        multiplier += change
        np.add(points, (weights * change)[..., None] * normal, out=points, where=change[..., None] != 0)

        volume, gradient = _surface_geometry(points, faces)
        for _ in range(6):
            response = np.sum(weights * np.sum(gradient * gradient, axis=-1), axis=1)
            delta = np.zeros_like(target)
            np.divide(target - volume, response, out=delta, where=response > 0)
            if not delta.any():
                break
            correction += delta
            scale = weights * delta[:, None]
            np.add(points, scale[..., None] * gradient, out=points, where=scale[..., None] != 0)
            volume, gradient = _surface_geometry(points, faces)
    return volume, correction


def pbd_volume_smoothing(timestep, position, velocity, acceleration, inv_mass, rest_volume, compliance,
                         triangles, face_component, valid, face_valid, iterations) -> VolumeSmoothingStep:
    """Smooth disjoint closed shells, with mass-scaled acceleration and (E,P,3) vectors.

    Shared (F,3) triangles have (F,) component IDs. Filter (E,F) face flags,
    padding and zero-area faces at prediction; skip empty or open components.
    Each round projects a quarter of the mean neighbor offset along the area
    normal with per-node XPBD history, then takes up to six mass-weighted
    Newton projections to the signed target. Target and smoothing compliance
    are (E,C), as are actual final volume and summed volume multiplier changes.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu'
            or np.any(triangles < 0) or np.any(triangles >= position.shape[1])):
        raise ValueError('expected in-range integer triangles (F,3)')
    if face_valid.shape != (len(position), len(triangles)) or face_valid.dtype != np.bool_:
        raise ValueError('expected boolean face_valid (E,F)')
    if rest_volume.ndim != 2 or len(rest_volume) != len(position) or compliance.shape != rest_volume.shape:
        raise ValueError('expected target and compliance (E,C)')
    if rest_volume.dtype != position.dtype or compliance.dtype != position.dtype:
        raise TypeError('expected matching particle and component precision')
    if (face_component.shape != (len(triangles),) or face_component.dtype.kind not in 'iu'
            or np.any(face_component < 0) or np.any(face_component >= rest_volume.shape[1])):
        raise ValueError('expected one in-range component ID per face')

    projected = prediction.predicted_position.copy()
    volume = np.zeros_like(rest_volume)
    correction = np.zeros_like(rest_volume)
    first, second, third = (projected[:, index] for index in triangles.T)
    area = np.cross(second - first, third - first)
    enabled = face_valid & valid[:, triangles].all(axis=-1) & np.any(area != 0, axis=-1)
    used = np.zeros_like(valid)
    for component in np.unique(face_component):
        slots = face_component == component
        masks = enabled[:, slots]
        for mask in np.unique(masks, axis=0):
            if not mask.any():
                continue
            rows = np.flatnonzero((masks == mask).all(axis=1))
            nodes, local = np.unique(triangles[slots][mask], return_inverse=True)
            index = np.ix_(rows, nodes)
            if used[index].any():
                raise ValueError('components must not share particles')
            used[index] = True
            target = rest_volume[rows, component]
            softness = compliance[rows, component]
            if not (np.isfinite(target).all() and np.isfinite(softness).all() and (softness >= 0).all()):
                raise ValueError('expected finite volume and finite nonnegative compliance')
            points = projected[index]
            volume[rows, component], correction[rows, component] = _smooth_shell(
                points, local.reshape(-1, 3), inv_mass[index], target, softness[:, None] / (dt * dt), iterations)
            projected[index] = points
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return VolumeSmoothingStep(prediction.predicted_position, projected, recovered, volume, correction)
