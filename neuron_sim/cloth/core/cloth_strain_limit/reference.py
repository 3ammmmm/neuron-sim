"""Jacobi projection of cloth stretch along the two material axes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm


class ClothStrainLimit(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray


def _material_weights(reference):
    first, second = np.moveaxis(reference[:, 1:] - reference[:, :1], 1, 0)
    det = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    scale = np.hypot.reduce(first, axis=1) * np.hypot.reduce(second, axis=1)
    valid = np.abs(det) > np.finfo(reference.dtype).eps * scale
    inverse = np.stack((second[:, ::-1], first[:, ::-1]), axis=1)
    inverse[:, 0, 1] *= -1
    inverse[:, 1, 0] *= -1
    inverse /= np.where(valid, det, 1)[:, None, None]
    inverse[~valid] = 0
    return np.concatenate((-inverse.sum(axis=1, keepdims=True), inverse), axis=1)


def cloth_strain_limit(reference, predicted_position, predicted_velocity, faces, inv_mass,
                       lower, upper, timestep, iterations) -> ClothStrainLimit:
    """Project a predicted (env, node, 3) state without integrating it again.

    Static UV triangles (face, 3, 2) follow integer faces (face, 3). Bounds
    on gradient column lengths broadcast to (env, face, 2), warp then weft.
    Inverse masses broadcast to (env, node); zero preserves prescribed states.
    Each round sums both axes and all faces from one snapshot. Degenerate
    UVs, zero-length columns and directions without mobility contribute zero.

    Velocity adds the projected displacement divided by timestep. node_force
    sums constraint loads on all nodes (multipliers divided by timestep²);
    reaction balances that load only on prescribed nodes.
    """
    shape = predicted_position.shape
    dtype = predicted_position.dtype
    if len(shape) != 3 or shape[-1] != 3 or predicted_velocity.shape != shape:
        raise ValueError('expected matching predicted states (env, node, 3)')
    if dtype not in (np.float32, np.float64) or predicted_velocity.dtype != dtype or reference.dtype != dtype:
        raise TypeError('expected matching float32 or float64 coordinates and velocities')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer triangles (face, 3)')
    if np.any(faces < 0) or np.any(faces >= shape[1]):
        raise IndexError('face vertex out of bounds')
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected material coordinates (face, 3, 2)')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    mass_inv = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), shape[:2])
    if not np.all(np.isfinite(mass_inv) & (mass_inv >= 0)):
        raise ValueError('expected finite nonnegative inverse masses')
    limits = (shape[0], len(faces), 2)
    lower = np.broadcast_to(np.asarray(lower, dtype=dtype), limits)
    upper = np.broadcast_to(np.asarray(upper, dtype=dtype), limits)
    if not np.all(np.isfinite(upper) & (lower >= 0) & (lower <= upper)):
        raise ValueError('expected finite ordered nonnegative stretch limits')

    weights = _material_weights(reference)
    mobility = (mass_inv[:, faces, None] * weights**2).sum(axis=2)
    position = predicted_position.copy()
    load = np.zeros_like(position)
    for _ in range(iterations):
        points = position[:, faces]
        edges = points[:, :, 1:] - points[:, :, :1]
        tangents = weights[:, 1:].swapaxes(-1, -2) @ edges
        length = norm(tangents)
        gap = np.clip(length, lower, upper) - length
        active = (length > 0) & (mobility > 0) & (gap != 0)
        factor = np.divide(gap, mobility * length, out=np.zeros_like(gap), where=active)
        local = weights @ (factor[..., None] * tangents)
        total = np.zeros_like(position)
        np.add.at(total, (slice(None), faces), local)
        load += total
        delta = mass_inv[..., None] * total
        np.add(position, delta, out=position, where=delta != 0)

    velocity = predicted_velocity.copy()
    displacement = position - predicted_position
    np.add(velocity, displacement / dt, out=velocity, where=displacement != 0)
    node_force = load / (dt * dt)
    reaction = np.where((mass_inv[..., None] == 0) & (node_force != 0), -node_force, 0)
    return ClothStrainLimit(position, velocity, node_force, reaction)
