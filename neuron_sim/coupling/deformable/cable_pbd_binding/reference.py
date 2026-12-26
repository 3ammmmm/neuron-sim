"""Compliant attachments between cable segments and PBD triangles."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class Nodes(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    inv_mass: np.ndarray
    force: np.ndarray
    valid: np.ndarray


class Side(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    reaction: np.ndarray
    anchor: np.ndarray


class CablePbdBinding(NamedTuple):
    cable: Side
    pbd: Side
    multiplier: np.ndarray
    no_response: np.ndarray


def run(cable: Nodes, pbd: Nodes, bindings, fraction, weights, compliance, constraint_valid,
        dt, iterations) -> CablePbdBinding:
    """Advance two (E, N, 3) systems with per-node (E, N) inverse mass and validity.

    Static (C, 5) rows index two cable nodes then three PBD nodes in local
    numbering. Fraction toward the second endpoint, compliance and enable
    mask are (E, C); triangle weights are (E, C, 3). Each ordered sweep
    projects cable anchor minus PBD anchor with a step-local vector multiplier.
    Reactions oppose external and binding forces at fixed nodes. Disabled or
    padded bindings have zero anchors; immovable bindings retain both anchors.
    """
    dtype = cable.position.dtype
    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if bindings.ndim != 2 or bindings.shape[1] != 5 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (C, 5) bindings')
    shape = (len(cable.position), len(bindings))
    if (fraction.shape != shape or compliance.shape != shape or constraint_valid.shape != shape
            or weights.shape != (*shape, 3)):
        raise ValueError('expected per-environment binding parameters')
    if constraint_valid.dtype != np.bool_ or any(field.dtype != dtype for field in (fraction, weights, compliance)):
        raise TypeError('expected boolean validity and binding parameters in node precision')

    predictions = []
    active = constraint_valid.copy()
    pairs, faces = bindings[:, :2], bindings[:, 2:]
    for nodes, indices in ((cable, pairs), (pbd, faces)):
        if nodes.position.dtype != dtype or len(nodes.position) != shape[0]:
            raise ValueError('both systems must share precision and environment count')
        prediction = pbd_predict(dt, nodes.position, nodes.velocity, nodes.inv_mass,
                                 nodes.force, (0, 0, 0), nodes.valid)
        if not np.isfinite(nodes.inv_mass[nodes.valid]).all():
            raise ValueError('expected finite inverse masses')
        if np.any(indices < 0) or np.any(indices >= nodes.position.shape[1]):
            raise ValueError('binding index out of range')
        active &= nodes.valid[:, indices].all(axis=-1)
        predictions.append(prediction)
    for indices in (pairs, faces):
        if np.any(np.diff(np.sort(indices[active.any(axis=0)]), axis=1) == 0):
            raise ValueError('active bindings require distinct nodes on each side')
    for values in (fraction[active], weights[active], compliance[active]):
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('expected finite nonnegative binding parameters')
    if (np.any(fraction[active] > 1) or np.any(weights[active] > 1)
            or np.any(np.abs(weights[active].sum(axis=-1) - 1) > 3 * np.finfo(dtype).eps)):
        raise ValueError('expected a segment fraction and normalized triangle weights')

    split = cable.position.shape[1]
    indices = bindings.astype(np.intp)
    indices[:, 2:] += split
    position = np.concatenate([state.predicted_position for state in predictions], axis=1)
    inv_mass = np.concatenate((cable.inv_mass, pbd.inv_mass), axis=1)
    gradient = np.zeros((*shape, 5), dtype=dtype)
    gradient[active, 0] = 1 - fraction[active]
    gradient[active, 1] = fraction[active]
    gradient[active, 2:] = -weights[active]
    mobility = np.where(active[..., None], inv_mass[:, indices], 0) * gradient
    response = (gradient * mobility).sum(axis=-1)
    solve = response > 0
    alpha = np.zeros_like(compliance)
    alpha[solve] = compliance[solve] / (dt * dt)
    multiplier = np.zeros_like(weights)
    for _ in range(iterations):
        for row, ends in enumerate(indices):
            env = np.flatnonzero(solve[:, row])
            points = position[env[:, None], ends]
            gap = (gradient[env, row, :, None] * points).sum(axis=1)
            soft = alpha[env, row, None]
            change = -(gap + soft * multiplier[env, row]) / (response[env, row, None] + soft)
            multiplier[env, row] += change
            moving, slots = np.nonzero(mobility[env, row])
            batch = env[moving]
            position[batch, ends[slots]] += mobility[batch, row, slots, None] * change[moving]

    load = np.zeros_like(position)
    for row, ends in enumerate(indices):
        load[:, ends] += gradient[:, row, :, None] * multiplier[:, row, None, :]

    def finish(nodes, prediction, section, local, coefficients):
        projected = position[:, section]
        velocity = pbd_velocity_recovery(dt, nodes.position, projected, nodes.inv_mass, nodes.valid)
        reaction = np.zeros_like(projected)
        fixed = prediction.fixed
        reaction[fixed] = -nodes.force[fixed] - load[:, section][fixed] / (dt * dt)
        anchor = (coefficients[..., None] * projected[:, local]).sum(axis=2)
        return Side(prediction.predicted_position, projected, velocity, reaction, anchor)

    return CablePbdBinding(finish(cable, predictions[0], slice(split), pairs, gradient[..., :2]),
                           finish(pbd, predictions[1], slice(split, None), faces, -gradient[..., 2:]),
                           multiplier, ~solve)
