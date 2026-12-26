"""Compliant constraints on pairs of signed tetrahedral region volumes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.shape.pbd_region_volume.reference import _geometry
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class VolumeRatioStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


def _joint_geometry(points, left, right, ratio):
    left_volume, left_gradient = _geometry(points, left)
    right_volume, right_gradient = _geometry(points, right)
    numerator, denominator = ratio.T
    residual = denominator * left_volume - numerator * right_volume
    gradient = denominator[:, None, None] * left_gradient - numerator[:, None, None] * right_gradient
    return residual, gradient


def pbd_volume_ratio(timestep, position, velocity, acceleration, inv_mass, target_ratio, compliance,
                     endpoints, membership, valid, constraint_valid, iterations) -> VolumeRatioStep:
    """Project pairs in order, using the latest positions for every pair.

    Particle vectors (E,P,3) include mass-adjusted acceleration. Weights and
    validity are (E,P). Boolean membership (C,2,T) selects two possibly
    overlapping sets from shared tetrahedra (T,4). Targets (E,C,2) are
    unnormalized pairs a:b defining b*V_left - a*V_right = 0. Compliance,
    activation and accumulated multipliers are (E,C). Empty sides, invalid
    nodes and zero joint response suppress the update, not zero volume.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if (endpoints.ndim != 2 or endpoints.shape[1] != 4 or endpoints.dtype.kind not in 'iu'
            or np.any(endpoints < 0) or np.any(endpoints >= position.shape[1])):
        raise ValueError('expected valid tetrahedron indices (T,4)')
    if membership.ndim != 3 or membership.shape[1:] != (2, len(endpoints)) or membership.dtype != np.bool_:
        raise ValueError('expected boolean membership (C,2,T)')
    shape = (len(position), len(membership))
    if (target_ratio.shape != (*shape, 2) or compliance.shape != shape or constraint_valid.shape != shape
            or constraint_valid.dtype != np.bool_):
        raise ValueError('expected target pairs (E,C,2), compliance and boolean activation (E,C)')
    if target_ratio.dtype != position.dtype or compliance.dtype != position.dtype:
        raise TypeError('constraint parameters must match particle precision')

    pairs = []
    for pair, sides in enumerate(membership):
        if not sides.any(axis=1).all():
            continue
        selected = sides.any(axis=0)
        cells = endpoints[selected]
        nodes, local = np.unique(cells, return_inverse=True)
        left, right = (local.reshape(cells.shape)[mask] for mask in sides[:, selected])
        env = np.flatnonzero(constraint_valid[:, pair] & valid[:, nodes].all(axis=1))
        ratio = target_ratio[env, pair]
        softness = compliance[env, pair]
        if not (np.isfinite(ratio).all() and np.isfinite(softness).all() and (softness >= 0).all()):
            raise ValueError('expected finite ratios and finite nonnegative compliance')
        pairs.append((pair, env, np.ix_(env, nodes), left, right, ratio, softness / (dt * dt)))

    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(compliance)
    for _ in range(iterations):
        for pair, env, index, left, right, ratio, alpha in pairs:
            points = projected[index]
            residual, gradient = _joint_geometry(points, left, right, ratio)
            weights = inv_mass[index]
            response = np.sum(weights * np.sum(gradient * gradient, axis=-1), axis=1)
            change = np.zeros_like(residual)
            np.divide(-residual - alpha * multiplier[env, pair], response + alpha, out=change, where=response > 0)
            multiplier[env, pair] += change
            scale = (weights * change[:, None])[..., None]
            np.add(points, scale * gradient, out=points, where=scale != 0)
            projected[index] = points
    velocity = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return VolumeRatioStep(prediction.predicted_position, projected, velocity, multiplier)
