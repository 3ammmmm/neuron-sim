"""Component-wise XPBD constraints on the curvature of a sampled chain."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class ChainCurvatureStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


def _curvature_geometry(points, reference_length):
    """Return curvature and Jacobian (environment, node, output xyz, input xyz)."""
    edges = np.diff(points, axis=1)
    lengths = norm(edges)
    usable = (lengths > 0).all(axis=1) & (reference_length > 0).all(axis=1)
    lengths = np.where(usable[:, None], lengths, 1)
    tangent = edges / lengths[..., None]
    dual = np.where(usable, reference_length.mean(axis=1), 1)
    curvature = (tangent[:, 1] - tangent[:, 0]) / dual[:, None]
    projector = np.eye(3, dtype=points.dtype) - tangent[..., :, None] * tangent[..., None, :]
    outer = projector / lengths[..., None, None] / dual[:, None, None, None]
    jacobian = np.stack((outer[:, 0], -outer.sum(axis=1), outer[:, 1]), axis=1)
    curvature[~usable] = 0
    jacobian[~usable] = 0
    return curvature, jacobian


def pbd_chain_curvature(timestep, position, velocity, acceleration, inv_mass, target_curvature,
                        reference_length, compliance, chain, closed, valid, constraint_valid,
                        iterations) -> ChainCurvatureStep:
    """Advance (E,P,3) particles with acceleration already scaled by inverse mass.

    A shared chain lists N distinct particle indices. Reference lengths (E,N-1)
    follow traversal order; closed chains append the last-to-first length.
    Targets and per-step multipliers are (E,N,3), compliance and enable bits
    (E,N). Open endpoints have no row but can move under neighboring rows.
    Sweep centers in chain order and components x,y,z with immediate updates.
    Skip invalid triples, zero current or reference edges and zero response.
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
    if not isinstance(closed, (bool, np.bool_)):
        raise TypeError('expected boolean closed flag')
    chain = np.asarray(chain)
    if chain.ndim != 1 or chain.dtype.kind not in 'iu' or chain.size < 2 + int(closed):
        raise ValueError('expected at least two open or three closed chain indices')
    if np.any(chain < 0) or np.any(chain >= position.shape[1]) or np.unique(chain).size != chain.size:
        raise ValueError('expected distinct in-range particle indices')
    shape = (len(position), chain.size)
    if target_curvature.shape != (*shape, 3) or compliance.shape != shape or constraint_valid.shape != shape:
        raise ValueError('expected per-node targets, compliance and constraint validity')
    if reference_length.shape != (len(position), chain.size - 1 + int(closed)):
        raise ValueError('expected one reference length per edge and environment')
    if constraint_valid.dtype != np.bool_ or any(
            array.dtype != dtype for array in (target_curvature, reference_length, compliance)):
        raise TypeError('expected boolean constraint validity and matching particle precision')

    rows = []
    centers = range(chain.size) if closed else range(1, chain.size - 1)
    for center in centers:
        nodes = chain[[center - 1, center, (center + 1) % chain.size]]
        active = constraint_valid[:, center] & valid[:, nodes].all(axis=1)
        slot = (active, center)
        reference = reference_length[np.ix_(active, [center - 1, center])]
        target = target_curvature[slot]
        softness = compliance[slot]
        if not np.isfinite(target).all() or any(
                not np.all(np.isfinite(values) & (values >= 0)) for values in (reference, softness)):
            raise ValueError('expected finite targets and finite nonnegative lengths and compliance')
        index = np.ix_(active, nodes)
        rows.append((index, slot, reference, target, softness / (dt * dt), inv_mass[index]))

    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(target_curvature)
    for _ in range(iterations):
        for index, slot, reference, target, alpha, weights in rows:
            points = projected[index]
            for axis in range(3):
                curvature, jacobian = _curvature_geometry(points, reference)
                gradient = jacobian[:, :, axis]
                response = np.sum(weights * np.sum(gradient ** 2, axis=2), axis=1)
                residual = target[:, axis] - curvature[:, axis] - alpha * multiplier[slot + (axis,)]
                change = np.zeros_like(alpha)
                np.divide(residual, response + alpha, out=change, where=response > 0)
                multiplier[slot + (axis,)] += change
                scale = weights * change[:, None]
                np.add(points, scale[..., None] * gradient, out=points, where=scale[..., None] != 0)
            projected[index] = points
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return ChainCurvatureStep(prediction.predicted_position, projected, recovered, multiplier)
