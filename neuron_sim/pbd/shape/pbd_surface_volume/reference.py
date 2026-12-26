"""Compliant signed-volume projection for disjoint closed triangle meshes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class SurfaceVolumeStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


def _surface_geometry(position, triangles):
    """Signed volume and its gradient for one consistently wound closed surface.

    On a closed vertex fan the edge terms cancel, so each incident face
    contributes its oriented double-area normal divided by six.
    """
    first, second, third = (position[:, index] for index in triangles.T)
    normal = np.cross(second - first, third - first)
    volume = np.sum((first - position[:, :1]) * normal, axis=-1).sum(axis=1) / 6
    gradient = np.zeros_like(position)
    for index in triangles.T:
        np.add.at(gradient, (slice(None), index), normal)
    return volume, gradient / 6


def pbd_surface_volume(timestep, position, velocity, acceleration, inv_mass, rest_volume, compliance,
                       triangles, face_component, valid, constraint_valid, iterations) -> SurfaceVolumeStep:
    """Advance (E, P, 3) particles with mass-scaled acceleration and (E, P) masks/weights.

    Shared triangles (F, 3) and component IDs (F,) must describe disjoint,
    consistently oriented closed meshes. Signed targets, compliance, enable
    bits and accumulated multipliers are (E, C). Padding disables the whole
    incident component. A zero weighted gradient leaves its multiplier alone.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu':
        raise ValueError('expected integer triangles (F, 3)')
    if np.any(triangles < 0) or np.any(triangles >= position.shape[1]):
        raise ValueError('particle index out of range')
    if (rest_volume.ndim != 2 or len(rest_volume) != len(position) or compliance.shape != rest_volume.shape
            or constraint_valid.shape != rest_volume.shape or constraint_valid.dtype != np.bool_):
        raise ValueError('expected (E, C) constraint parameters and boolean mask')
    if rest_volume.dtype != position.dtype or compliance.dtype != position.dtype:
        raise TypeError('constraint parameters must match particle precision')
    if (face_component.shape != (len(triangles),) or face_component.dtype.kind not in 'iu'
            or np.any(face_component < 0) or np.any(face_component >= rest_volume.shape[1])):
        raise ValueError('expected one valid component index per triangle')

    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(rest_volume)
    used = np.zeros(position.shape[1], bool)
    for component in np.unique(face_component):
        faces = triangles[face_component == component]
        nodes, inverse = np.unique(faces, return_inverse=True)
        if used[nodes].any():
            raise ValueError('components must not share particles')
        used[nodes] = True
        local = inverse.reshape(faces.shape)
        active = constraint_valid[:, component] & valid[:, nodes].all(axis=1)
        target = rest_volume[active, component]
        softness = compliance[active, component]
        if not (np.isfinite(target).all() and np.isfinite(softness).all() and (softness >= 0).all()):
            raise ValueError('expected finite signed volume and finite nonnegative compliance')
        alpha = softness / (dt * dt)
        index = np.ix_(active, nodes)
        points = projected[index]
        weights = inv_mass[index]
        total = np.zeros_like(target)
        for _ in range(iterations):
            volume, gradient = _surface_geometry(points, local)
            response = np.sum(weights * np.sum(gradient * gradient, axis=-1), axis=1)
            change = np.zeros_like(total)
            np.divide(target - volume - alpha * total, response + alpha, out=change, where=response > 0)
            total += change
            scale = weights * change[:, None]
            np.add(points, scale[..., None] * gradient, out=points, where=scale[..., None] != 0)
        projected[index] = points
        multiplier[active, component] = total
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return SurfaceVolumeStep(prediction.predicted_position, projected, recovered, multiplier)
