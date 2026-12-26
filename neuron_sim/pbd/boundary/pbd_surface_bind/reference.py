"""Compliant particle attachments to moving barycentric surface points."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class SurfaceBind(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    anchor: np.ndarray
    multiplier: np.ndarray
    correction: np.ndarray
    no_response: np.ndarray


def pbd_surface_bind(timestep, position, velocity, acceleration, inv_mass, weights, compliance,
                     bindings, valid, constraint_valid, iterations) -> SurfaceBind:
    """Bind each (C, 4) row's first particle to its three distinct face vertices.

    Particle vectors (E, P, 3) use mass-scaled acceleration. Weights (E, C, 3)
    are nonnegative and sum to one. Compliance and constraint validity are
    (E, C). Each sweep immediately commits corrections for node minus anchor.
    Return final anchors, accumulated vector multipliers and (E, C, 4, 3)
    cumulative position corrections in binding order. Disabled or padded rows
    have zero anchors; they and immovable rows report no_response.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse masses')
    if bindings.ndim != 2 or bindings.shape[1] != 4 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (C, 4) bindings')
    if np.any(bindings < 0) or np.any(bindings >= position.shape[1]):
        raise ValueError('binding index out of range')
    shape = (len(position), len(bindings))
    if weights.shape != (*shape, 3) or compliance.shape != shape or constraint_valid.shape != shape:
        raise ValueError('expected (E, C, 3) weights and (E, C) compliance and validity')
    if constraint_valid.dtype != np.bool_ or weights.dtype != dtype or compliance.dtype != dtype:
        raise TypeError('expected boolean validity and weights and compliance in particle precision')
    active = constraint_valid & valid[:, bindings].all(axis=-1)
    if np.any(np.diff(np.sort(bindings[active.any(axis=0)]), axis=1) == 0):
        raise ValueError('active bindings require four distinct particles')
    bary = weights[active]
    if (not np.isfinite(bary).all() or np.any((bary < 0) | (bary > 1))
            or np.any(np.abs(bary.sum(axis=-1) - 1) > 3 * np.finfo(dtype).eps)):
        raise ValueError('active barycentric weights must be finite, nonnegative and sum to one')
    if not np.isfinite(compliance[active]).all() or np.any(compliance[active] < 0):
        raise ValueError('active compliance must be finite and nonnegative')

    projected = prediction.predicted_position.copy()
    gradient = np.zeros((*shape, 4), dtype=dtype)
    gradient[..., 0] = 1
    gradient[..., 1:] = -np.where(active[..., None], weights, 0)
    mobility = np.where(active[..., None], inv_mass[:, bindings], 0) * gradient
    response = (mobility * gradient).sum(axis=-1)
    solve = response > 0
    alpha = np.zeros_like(compliance)
    alpha[solve] = compliance[solve] / (dt * dt)
    multiplier = np.zeros_like(weights)
    correction = np.zeros((*shape, 4, 3), dtype=dtype)
    for _ in range(iterations):
        for row, indices in enumerate(bindings):
            env = np.flatnonzero(solve[:, row])
            slots = (env[:, None], indices)
            offset = (gradient[env, row, :, None] * projected[slots]).sum(axis=1)
            scaled = alpha[env, row, None]
            change = -(offset + scaled * multiplier[env, row]) / (response[env, row, None] + scaled)
            multiplier[env, row] += change
            delta = mobility[env, row, :, None] * change[:, None, :]
            correction[env, row] += delta
            moving, ends = np.nonzero(mobility[env, row])
            projected[env[moving], indices[ends]] += delta[moving, ends]

    anchor = np.zeros_like(weights)
    env, rows = np.nonzero(active)
    vertices = projected[env[:, None], bindings[rows, 1:]]
    anchor[active] = (bary[..., None] * vertices).sum(axis=1)
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return SurfaceBind(prediction.predicted_position, projected, recovered, anchor, multiplier, correction, ~solve)
