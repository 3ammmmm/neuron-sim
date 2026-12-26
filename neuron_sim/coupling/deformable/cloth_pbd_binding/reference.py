"""Two-way compliant binding between cloth and PBD triangles."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class Surface(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    inv_mass: np.ndarray
    valid: np.ndarray


class SurfaceStep(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    reaction: np.ndarray


class ClothPbdBinding(NamedTuple):
    cloth: SurfaceStep
    pbd: SurfaceStep
    point_position: np.ndarray
    point_velocity: np.ndarray
    multiplier: np.ndarray
    no_response: np.ndarray


def advance(timestep, cloth: Surface, pbd: Surface, bindings, weights, rest_gap,
            compliance, constraint_valid, iterations=1) -> ClothPbdBinding:
    """Drift with supplied velocities, project in row order, then recover both states.

    Each side has (E,N,3) vectors and (E,N) inverse masses and validity.
    Static (C,2,3) indices are local to cloth then PBD. Weights (E,C,2,3)
    interpolate each triangle. The constraint is PBD minus cloth minus the
    world-space (E,C,3) rest_gap. Compliance and enable bits are (E,C).
    Fixed nodes stay at rest; reaction is the balancing support force.
    Final material vectors (E,C,2,3) vanish on disabled or padded rows.
    """
    dtype = cloth.position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 states')
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if bindings.ndim != 3 or bindings.shape[1:] != (2, 3) or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (C,2,3) bindings')
    shape = (len(cloth.position), len(bindings))
    if (weights.shape != (*shape, 2, 3) or rest_gap.shape != (*shape, 3)
            or compliance.shape != shape or constraint_valid.shape != shape):
        raise ValueError('inconsistent binding fields')
    if constraint_valid.dtype != np.bool_ or any(field.dtype != dtype for field in (weights, rest_gap, compliance)):
        raise TypeError('expected boolean mask and matching binding precision')

    active = constraint_valid.copy()
    projected = []
    for side, surface in enumerate((cloth, pbd)):
        position, velocity, inv_mass, valid = surface
        if (position.ndim != 3 or position.shape[::2] != (shape[0], 3) or velocity.shape != position.shape
                or inv_mass.shape != position.shape[:2] or valid.shape != inv_mass.shape):
            raise ValueError('inconsistent surface fields')
        if valid.dtype != np.bool_ or any(field.dtype != dtype for field in (position, velocity, inv_mass)):
            raise TypeError('expected boolean validity and matching surface precision')
        if not np.isfinite(inv_mass[valid]).all() or np.any(inv_mass[valid] < 0):
            raise ValueError('expected finite nonnegative inverse masses')
        indices = bindings[:, side]
        if np.any(indices < 0) or np.any(indices >= position.shape[1]):
            raise ValueError('surface index out of range')
        active &= valid[:, indices].all(axis=-1)
        moving = valid & (inv_mass > 0)
        predicted = np.where(valid[..., None], position, 0)
        predicted[moving] += dt * velocity[moving]
        projected.append(predicted)

    if np.any(np.diff(np.sort(bindings[active.any(axis=0)]), axis=-1) == 0):
        raise ValueError('active triangles require distinct vertices')
    bary = weights[active]
    if (not np.isfinite(bary).all() or np.any((bary < 0) | (bary > 1))
            or np.any(np.abs(bary.sum(axis=-1) - 1) > 3 * np.finfo(dtype).eps)):
        raise ValueError('invalid barycentric weights')
    if (not np.isfinite(rest_gap[active]).all() or not np.isfinite(compliance[active]).all()
            or np.any(compliance[active] < 0)):
        raise ValueError('expected finite offsets and finite nonnegative compliance')

    multiplier = np.zeros_like(rest_gap)
    gradients = np.where(active[..., None, None], weights, 0)
    gradients[:, :, 0] *= -1
    mobility = np.zeros_like(weights)
    for side, surface in enumerate((cloth, pbd)):
        mass_inv = surface.inv_mass[:, bindings[:, side]]
        mobility[:, :, side] = np.where(active[..., None], mass_inv, 0) * gradients[:, :, side]
    response = (mobility * gradients).sum(axis=(2, 3))
    solve = response > 0
    for _ in range(iterations):
        for row, pair in enumerate(bindings):
            env = np.flatnonzero(solve[:, row])
            gap = -rest_gap[env, row]
            for side, indices in enumerate(pair):
                vertices = projected[side][env[:, None], indices]
                gap += (gradients[env, row, side, :, None] * vertices).sum(axis=1)
            alpha = compliance[env, row, None] / (dt * dt)
            change = -(gap + alpha * multiplier[env, row]) / (response[env, row, None] + alpha)
            multiplier[env, row] += change
            for side, indices in enumerate(pair):
                scale = mobility[env, row, side]
                batch, corner = np.nonzero(scale)
                projected[side][env[batch], indices[corner]] += scale[batch, corner, None] * change[batch]

    point_position = np.zeros_like(weights)
    point_velocity = np.zeros_like(weights)
    steps = []
    env, rows = np.nonzero(active)
    for side, surface in enumerate((cloth, pbd)):
        position = projected[side]
        velocity = pbd_velocity_recovery(dt, surface.position, position, surface.inv_mass, surface.valid)
        slots = (env[:, None], bindings[rows, side])
        for points, field in ((point_position, position), (point_velocity, velocity)):
            points[env, rows, side] = (bary[:, side, :, None] * field[slots]).sum(axis=1)
        reaction = np.zeros_like(position)
        force = gradients[env, rows, side, :, None] * multiplier[env, rows, None, :] / (dt * dt)
        np.add.at(reaction, slots, np.where(surface.inv_mass[slots][..., None] == 0, -force, 0))
        steps.append(SurfaceStep(position, velocity, reaction))
    return ClothPbdBinding(*steps, point_position, point_velocity, multiplier, ~solve)
