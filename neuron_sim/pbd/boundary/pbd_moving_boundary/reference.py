"""Unilateral XPBD projection against prescribed translating planes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class MovingBoundaryStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    gap: np.ndarray
    multiplier: np.ndarray
    tangent_multiplier: np.ndarray
    boundary_reaction: np.ndarray


def pbd_moving_boundary(timestep, position, velocity, acceleration, inv_mass, nodes, plane_point,
                        normal, plane_velocity, compliance, friction, valid, constraint_valid,
                        iterations) -> MovingBoundaryStep:
    """Advance (E, P, 3) nodes with mass-scaled acceleration and ordered (C,) indices.

    Each (E, C, 3) plane point starts at t=0 and translates at constant velocity.
    The normalized normal points into the allowed half-space. Each sweep updates
    shared nodes immediately. Multipliers start at zero and tangential slip is
    relative to the moving surface over the whole step. Return final signed gaps
    (including fixed nodes) and per-slot reaction forces on the planes. Invalid
    slots have zero outputs.
    """
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if np.any(~np.isfinite(inv_mass[valid])):
        raise ValueError('expected finite inverse masses')
    if nodes.ndim != 1 or nodes.dtype.kind not in 'iu' or np.any(nodes < 0) or np.any(nodes >= position.shape[1]):
        raise ValueError('expected in-range integer node indices')
    shape = (len(position), len(nodes))
    vectors = plane_point, normal, plane_velocity
    if any(array.shape != (*shape, 3) for array in vectors):
        raise ValueError('expected (E, C, 3) plane vectors')
    scalars = constraint_valid, compliance, friction
    if constraint_valid.dtype != np.bool_ or any(array.shape != shape for array in scalars):
        raise ValueError('expected (E, C) parameters and boolean mask')
    if any(array.dtype != dtype for array in (*vectors, compliance, friction)):
        raise TypeError('plane arrays must match particle precision')
    active = constraint_valid & valid[:, nodes]
    if any(not np.isfinite(array[active]).all() for array in (*vectors, compliance, friction)):
        raise ValueError('expected finite active plane data')
    length = np.hypot.reduce(normal[active], axis=-1)
    if np.any(length == 0) or np.any(compliance[active] < 0) or np.any(friction[active] < 0):
        raise ValueError('expected nonzero normals and nonnegative compliance and friction')

    unit = np.zeros_like(normal)
    unit[active] = normal[active] / length[:, None]
    travel = np.zeros_like(plane_velocity)
    travel[active] = dt * plane_velocity[active]
    end = np.zeros_like(plane_point)
    end[active] = plane_point[active] + travel[active]
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(compliance)
    tangent = np.zeros_like(normal)
    dynamic = active & prediction.dynamic[:, nodes]
    scaled = np.zeros_like(compliance)
    scaled[dynamic] = compliance[dynamic] / (dt * dt)
    for _ in range(iterations):
        for slot, node in enumerate(nodes):
            env = np.flatnonzero(dynamic[:, slot])
            index = env, slot
            direction = unit[index]
            weight = inv_mass[env, node]
            point = projected[env, node]
            gap = np.sum((point - end[index]) * direction, axis=-1)
            alpha = scaled[index]
            old = multiplier[index]
            new = np.maximum(0, old - (gap + alpha * old) / (weight + alpha))

            radius = friction[index] * new
            drag = radius > 0
            relative = point[drag] - position[env[drag], node] - travel[env[drag], slot]
            axis = direction[drag]
            slip = relative - np.sum(relative * axis, axis=-1, keepdims=True) * axis
            trial = np.zeros_like(direction)
            trial[drag] = tangent[env[drag], slot] - slip / weight[drag, None]
            norm = np.hypot.reduce(trial, axis=-1)
            outside = norm > radius
            trial[outside] *= (radius[outside] / norm[outside])[:, None]
            change = (new - old)[:, None] * direction + (trial - tangent[index])
            responding = (old > 0) | (new > 0)
            projected[env[responding], node] += weight[responding, None] * change[responding]
            multiplier[index] = new
            tangent[index] = trial

    gap = np.zeros_like(compliance)
    gap[active] = np.sum((projected[:, nodes][active] - end[active]) * unit[active], axis=-1)
    reaction = np.zeros_like(normal)
    loaded = multiplier > 0
    reaction[loaded] = -(multiplier[loaded, None] * unit[loaded] + tangent[loaded]) / (dt * dt)
    speed = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return MovingBoundaryStep(prediction.predicted_position, projected, speed, gap, multiplier, tangent, reaction)
