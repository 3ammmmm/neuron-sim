"""Compliant attachments between embedded FEM points and PBD material points."""

from typing import NamedTuple

import numpy as np


class FemPbdProjection(NamedTuple):
    fem_position: np.ndarray
    pbd_position: np.ndarray
    fem_velocity: np.ndarray
    pbd_velocity: np.ndarray
    fem_support_impulse: np.ndarray
    pbd_support_impulse: np.ndarray
    fem_anchor: np.ndarray
    pbd_anchor: np.ndarray
    response: np.ndarray
    multiplier: np.ndarray
    no_response: np.ndarray


def project(timestep, fem_position, fem_velocity, fem_inv_mass, pbd_position, pbd_velocity, pbd_inv_mass,
            tets, tet_valid, owner, fem_weights, particles, pbd_weights, compliance, constraint_valid,
            iterations) -> FemPbdProjection:
    """Project predicted (E,N,3) states; zero (E,N) inverse mass fixes a node.

    Use fem_embedded_surface owner (C,) and weights (C,4) with tets (T,4)
    and tet_valid (E,T). PBD indices (C,K) use weights (E,C,K). Compliance
    and constraint_valid are (E,C). Skip disabled rows, missing owners and
    invalid cells (both anchors zero). Immovable rows retain their anchors.

    Each sweep commits FEM-minus-PBD rows immediately in input order. Return
    final anchors, unregularized response, cumulative vector multipliers and
    support impulses exerted on fixed nodes. Add realized displacement / dt
    to predicted velocities without advancing either system a second time.
    """
    dtype = fem_position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite scalar timestep')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if dtype not in (np.float32, np.float64) or any(array.dtype != dtype for array in (
        fem_velocity, fem_inv_mass, pbd_position, pbd_velocity, pbd_inv_mass, fem_weights, pbd_weights, compliance
    )):
        raise TypeError('states, inverse masses, weights and compliance must share float32 or float64 precision')
    for position, velocity, mass in ((fem_position, fem_velocity, fem_inv_mass),
                                     (pbd_position, pbd_velocity, pbd_inv_mass)):
        if (position.ndim != 3 or position.shape[2] != 3 or len(position) != len(fem_position)
                or velocity.shape != position.shape or mass.shape != position.shape[:2]):
            raise ValueError('expected matching nodal states (E,N,3) and inverse masses (E,N)')
        if not np.isfinite(mass).all() or np.any(mass < 0):
            raise ValueError('expected finite nonnegative inverse masses')
    if (owner.ndim != 1 or tets.ndim != 2 or tets.shape[1] != 4 or particles.ndim != 2
            or len(particles) != len(owner) or not particles.shape[1]
            or any(array.dtype.kind not in 'iu' for array in (owner, tets, particles))):
        raise ValueError('expected integer owner (C,), tets (T,4) and particles (C,K)')
    nenv, split = fem_position.shape[:2]
    shape = (nenv, len(owner))
    if (tet_valid.shape != (nenv, len(tets)) or constraint_valid.shape != shape or compliance.shape != shape
            or fem_weights.shape != (len(owner), 4) or pbd_weights.shape != (nenv, *particles.shape)):
        raise ValueError('inconsistent element masks or binding shapes')
    if tet_valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    for indices, size in ((tets, split), (particles, pbd_position.shape[1])):
        if np.any(indices < 0) or np.any(indices >= size):
            raise IndexError('node index out of bounds')

    bound = (owner >= 0) & (owner < len(tets))
    active = np.zeros(shape, dtype=bool)
    active[:, bound] = constraint_valid[:, bound] & tet_valid[:, owner[bound]]
    rows = np.flatnonzero(active.any(axis=0))
    nodes = np.column_stack((tets[owner[rows]].astype(np.intp), split + particles[rows].astype(np.intp)))
    if np.any(np.diff(np.sort(nodes, axis=1), axis=1) == 0):
        raise ValueError('active bindings require distinct nodes on each side')
    for weights in (fem_weights[rows], pbd_weights[active]):
        if (not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 1))
                or np.any(abs(weights.sum(axis=1) - 1) > weights.shape[1] * np.finfo(dtype).eps)):
            raise ValueError('expected nonnegative normalized barycentric weights')
    if not np.isfinite(compliance[active]).all() or np.any(compliance[active] < 0):
        raise ValueError('expected finite nonnegative compliance')

    predicted = np.concatenate((fem_position, pbd_position), axis=1)
    projected = predicted.copy()
    inv_mass = np.concatenate((fem_inv_mass, pbd_inv_mass), axis=1)
    response = np.zeros(shape, dtype=dtype)
    multiplier = np.zeros((*shape, 3), dtype=dtype)
    support = np.zeros_like(predicted)
    constraints = []
    for row, indices in zip(rows, nodes, strict=True):
        env = np.flatnonzero(active[:, row])
        gradient = np.column_stack((np.broadcast_to(fem_weights[row], (len(env), 4)), -pbd_weights[env, row]))
        mobility = inv_mass[env[:, None], indices] * gradient
        response[env, row] = (mobility * gradient).sum(axis=1)
        solve = response[env, row] > 0
        env = env[solve]
        alpha = compliance[env, row, None] / (dt * dt)
        constraints.append((row, indices, env, gradient[solve], mobility[solve], alpha))

    for _ in range(iterations):
        for row, indices, env, gradient, mobility, alpha in constraints:
            slots = (env[:, None], indices)
            gap = (gradient[..., None] * projected[slots]).sum(axis=1)
            change = -(gap + alpha * multiplier[env, row]) / (response[env, row, None] + alpha)
            multiplier[env, row] += change
            moving, ends = np.nonzero(mobility)
            projected[env[moving], indices[ends]] += mobility[moving, ends, None] * change[moving]

    fem_anchor = np.zeros_like(multiplier)
    pbd_anchor = np.zeros_like(multiplier)
    for row, indices in zip(rows, nodes, strict=True):
        env = np.flatnonzero(active[:, row])
        fem_anchor[env, row] = fem_weights[row] @ projected[env[:, None], indices[:4]]
        pbd_anchor[env, row] = (pbd_weights[env, row, :, None] * projected[env[:, None], indices[4:]]).sum(axis=1)
        impulse = multiplier[env, row, None, :] / dt
        support[env[:, None], indices[:4]] -= fem_weights[row, :, None] * impulse
        support[env[:, None], indices[4:]] += pbd_weights[env, row, :, None] * impulse
    support[inv_mass > 0] = 0
    velocity = np.concatenate((fem_velocity, pbd_velocity), axis=1)
    changed = (projected != predicted) & (inv_mass[..., None] > 0)
    velocity[changed] += (projected[changed] - predicted[changed]) / dt
    return FemPbdProjection(projected[:, :split], projected[:, split:], velocity[:, :split], velocity[:, split:],
                            support[:, :split], support[:, split:], fem_anchor, pbd_anchor, response, multiplier,
                            response == 0)
