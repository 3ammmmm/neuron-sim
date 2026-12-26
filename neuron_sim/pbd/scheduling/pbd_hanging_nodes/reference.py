"""Sequential PBD displacement ties for nonmatching edges and faces."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class HangingNodes(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    reaction: np.ndarray
    correction: np.ndarray
    active: np.ndarray
    no_response: np.ndarray


def pbd_hanging_nodes(timestep, position, velocity, acceleration, inv_mass, rest_position,
                      weights, bindings, valid, constraint_valid, iterations) -> HangingNodes:
    """Tie fine displacements to interpolated coarse displacements relative to rest_position.

    Particle vectors are (E,P,3), with mass-scaled acceleration. Each shared
    (C,3) or (C,4) binding lists the fine node first, then an edge or triangle.
    In mixed tables an edge ends in -1 with zero last weight. Convex weights
    are (E,C,K-1) for binding width K. Invalid or disabled rows are inactive.
    Each sweep commits in row order. Reaction (E,C,K,3) accumulates J.T*dλ
    including supports; correction is its inverse-mass-scaled displacement.
    no_response includes inactive rows and rows with zero effective mobility.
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
    if bindings.ndim != 2 or bindings.shape[1] not in (3, 4) or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (C,3) or (C,4) bindings')
    count, width = bindings.shape
    shape = (len(position), count)
    if rest_position.shape != position.shape or weights.shape != (*shape, width - 1) or constraint_valid.shape != shape:
        raise ValueError('expected matching rest positions, interpolation weights and relation masks')
    if rest_position.dtype != dtype or weights.dtype != dtype or constraint_valid.dtype != np.bool_:
        raise TypeError('expected particle precision and boolean relation masks')

    projected = prediction.predicted_position.copy()
    reaction = np.zeros((*shape, width, 3), dtype=dtype)
    correction = np.zeros_like(reaction)
    active = np.zeros(shape, bool)
    solve = np.zeros(shape, bool)
    rows = []
    for row, binding in enumerate(bindings):
        padded = width == 4 and binding[-1] == -1
        nodes = binding[:-1] if padded else binding
        if np.any(nodes < 0) or np.any(nodes >= position.shape[1]) or len(np.unique(nodes)) != len(nodes):
            continue
        bary = weights[:, row]
        usable = constraint_valid[:, row] & valid[:, nodes].all(axis=1)
        usable &= np.isfinite(rest_position[:, nodes]).all(axis=(1, 2))
        usable &= ((bary >= 0) & (bary <= 1)).all(axis=1)
        if padded:
            usable &= bary[:, -1] == 0
        error = np.abs(bary[usable].sum(axis=1) - 1)
        active[usable, row] = error <= (len(nodes) - 1) * np.finfo(dtype).eps
        env = np.flatnonzero(active[:, row])
        gradient = np.ones((len(env), len(nodes)), dtype=dtype)
        gradient[:, 1:] = -bary[env, :len(nodes) - 1]
        mass_inv = inv_mass[env[:, None], nodes]
        response = (mass_inv * gradient**2).sum(axis=1)
        moving = response > 0
        solve[env, row] = moving
        if moving.any():
            rows.append((row, nodes, env[moving], gradient[moving], mass_inv[moving], response[moving]))

    for _ in range(iterations):
        for row, nodes, env, gradient, mass_inv, response in rows:
            slots = (env[:, None], nodes)
            displacement = projected[slots] - rest_position[slots]
            residual = (gradient[..., None] * displacement).sum(axis=1)
            impulse = gradient[..., None] * (-residual / response[:, None])[:, None, :]
            delta = mass_inv[..., None] * impulse
            reaction[env, row, :len(nodes)] += impulse
            correction[env, row, :len(nodes)] += delta
            batch, local = np.nonzero(mass_inv)
            projected[env[batch], nodes[local]] += delta[batch, local]

    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return HangingNodes(prediction.predicted_position, projected, recovered, reaction, correction, active, ~solve)
