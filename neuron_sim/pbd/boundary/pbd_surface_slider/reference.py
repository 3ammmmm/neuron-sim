"""Local triangle walks and compliant point-to-surface projections."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class SurfaceSlider(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    face: np.ndarray
    weights: np.ndarray
    anchor: np.ndarray
    multiplier: np.ndarray
    boundary: np.ndarray
    no_response: np.ndarray


def _check_mesh(triangles, adjacency, particles):
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or adjacency.shape != triangles.shape
            or triangles.dtype.kind not in 'iu' or adjacency.dtype.kind != 'i'):
        raise ValueError('expected integer triangles and signed adjacency (F, 3)')
    if np.any(triangles < 0) or np.any(triangles >= particles):
        raise ValueError('triangle index out of range')
    if np.any(adjacency < -1) or np.any(adjacency >= len(triangles)):
        raise ValueError('neighbor out of range')
    for face, slot in zip(*np.nonzero(adjacency >= 0), strict=True):
        neighbor = adjacency[face, slot]
        back = np.flatnonzero(adjacency[neighbor] == face)
        edge = set(np.delete(triangles[face], slot))
        if (face == neighbor or len(back) != 1 or len(edge) != 2
                or edge != set(np.delete(triangles[neighbor], back[0]))
                or triangles[face, slot] == triangles[neighbor, back[0]]):
            raise ValueError('expected reciprocal neighbors across the same edge')


def _walk(position, valid, point, triangles, adjacency, face, start):
    visited = {}
    while True:
        nodes = triangles[face]
        if point in nodes or not valid[nodes].all():
            return None
        vertices = position[nodes]
        first, second = vertices[1:] - vertices[0]
        area = np.cross(first, second)
        squared = area @ area
        if squared == 0:
            return None
        normal = area / np.sqrt(squared)
        visited[face] = normal
        offset = position[point] - vertices[0]
        target = np.empty(3, position.dtype)
        target[1] = np.cross(offset, second) @ area / squared
        target[2] = np.cross(first, offset) @ area / squared
        target[0] = 1 - target[1:].sum()
        outside = target < 0
        if not outside.any():
            return face, target, normal, False

        times = np.full_like(start, np.inf)
        times[outside] = start[outside] / (start[outside] - target[outside])
        slot = times.argmin()
        neighbor = adjacency[face, slot]
        if neighbor == -1 or neighbor in visited:
            left, right = (slot + 1) % 3, (slot + 2) % 3
            edge = vertices[right] - vertices[left]
            fraction = (position[point] - vertices[left]) @ edge / (edge @ edge)
            target[slot] = 0
            target[right] = np.clip(fraction, 0, 1)
            target[left] = 1 - target[right]
            if neighbor == -1:
                return face, target, normal, True
            mapped = (triangles[neighbor, :, None] == nodes) @ target
            return neighbor, mapped, visited[neighbor], False

        hit = start + times[slot] * (target - start)
        hit[slot] = 0
        start = (triangles[neighbor, :, None] == nodes) @ hit
        face = neighbor


def pbd_surface_slider(timestep, position, velocity, acceleration, inv_mass, points, triangles, adjacency,
                       face, weights, compliance, valid, constraint_valid, iterations, lock_edge=True):
    """Advance (E,P,3) particles and return reusable face and weight history.

    points (C,) indexes sliders. adjacency[f,k] is the neighbor opposite
    triangles[f,k], or -1. Starting at weights (E,C,3) on face (E,C), walk
    toward the projected point, reprojecting on each new plane. First exit
    wins (lowest slot on ties); a revisit retains the visited side of the
    crease. At an open edge clamp the anchor to the segment; lock_edge
    also removes outward
    overshoot with a hard stop. boundary reports remaining overshoot, not
    exact contact. Inward motion releases the stop.

    Each sweep commits rows in order. The world normal multiplier starts
    at zero each step. Final geometry is read even for zero sweeps. Missing
    geometry, disabled rows and padding give face -1 and zero weights.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse masses')
    _check_mesh(triangles, adjacency, position.shape[1])
    if (points.ndim != 1 or points.dtype.kind not in 'iu' or np.any(points < 0)
            or np.any(points >= position.shape[1])):
        raise ValueError('invalid slider indices')
    shape = (len(position), len(points))
    if (face.shape != shape or weights.shape != (*shape, 3) or compliance.shape != shape
            or constraint_valid.shape != shape):
        raise ValueError('inconsistent slider shapes')
    if (face.dtype.kind not in 'iu' or weights.dtype != dtype or compliance.dtype != dtype
            or constraint_valid.dtype != np.bool_ or not isinstance(lock_edge, (bool, np.bool_))):
        raise TypeError('expected integer faces, particle precision parameters and boolean flags')
    active = constraint_valid & valid[:, points]
    if np.any(face[active] < 0) or np.any(face[active] >= len(triangles)):
        raise ValueError('initial face out of range')
    bary = weights[active]
    if (not np.isfinite(bary).all() or np.any(bary < 0) or np.any(bary > 1)
            or np.any(abs(bary.sum(axis=1) - 1) > 3 * np.finfo(dtype).eps)):
        raise ValueError('expected normalized nonnegative weights')
    if not np.isfinite(compliance[active]).all() or np.any(compliance[active] < 0):
        raise ValueError('invalid compliance')

    predicted = prediction.predicted_position
    projected = predicted.copy()
    current = np.full(shape, -1, np.int32)
    parameter = np.zeros_like(weights)
    anchor = np.zeros_like(weights)
    multiplier = np.zeros_like(weights)
    boundary = np.zeros(shape, bool)
    no_response = np.ones(shape, bool)
    current[active] = face[active]
    parameter[active] = weights[active]
    for sweep in range(iterations + 1):
        for env, row in zip(*np.nonzero(current >= 0), strict=True):
            key = env, row
            point = points[row]
            state = projected[env]
            located = _walk(state, valid[env], point, triangles, adjacency, current[key], parameter[key])
            if located is None:
                current[key], parameter[key], boundary[key] = -1, 0, False
                continue
            current[key], parameter[key], normal, boundary[key] = located
            nodes = triangles[current[key]]
            bary = parameter[key]
            target = bary @ state[nodes]
            mobility = inv_mass[env, nodes] * bary
            mass = inv_mass[env, point]
            response = mass + mobility @ bary
            if sweep == iterations:
                anchor[key] = target
                no_response[key] = response == 0
                continue
            if response == 0:
                continue
            offset = state[point] - target
            alpha = compliance[key] / (dt * dt)
            residual = normal @ (offset + alpha * multiplier[key])
            change = -normal * (residual / (response + alpha))
            multiplier[key] += change
            if boundary[key] and lock_edge:
                change -= (offset - normal * (normal @ offset)) / response
            if mass:
                state[point] += mass * change
            moving = mobility > 0
            state[nodes[moving]] -= mobility[moving, None] * change

    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return SurfaceSlider(predicted, projected, recovered, current, parameter, anchor, multiplier, boundary, no_response)
