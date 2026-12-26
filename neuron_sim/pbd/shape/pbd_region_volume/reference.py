"""Compliant signed-volume budgets over overlapping sets of tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class RegionVolumeStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


def _geometry(points, cells):
    """Return one signed volume per environment and its nodal derivatives."""
    origin, second, third, fourth = (points[:, index] for index in cells.T)
    edge2, edge3, edge4 = second - origin, third - origin, fourth - origin
    normal = np.cross(edge3, edge4)
    volume = np.sum(edge2 * normal, axis=-1).sum(axis=1) / 6
    side3, side4 = np.cross(edge4, edge2), np.cross(edge2, edge3)
    gradient = np.zeros_like(points)
    for nodes, contribution in zip(cells.T, (-(normal + side3 + side4), normal, side3, side4), strict=True):
        np.add.at(gradient, (slice(None), nodes), contribution)
    return volume, gradient / 6


def project(timestep, position, velocity, acceleration, inv_mass, rest_volume, compliance,
            endpoints, membership, valid, constraint_valid, iterations) -> RegionVolumeStep:
    """Predict once, project in region order each round, then recover velocity.

    Particle vectors (E,P,3) use mass-adjusted acceleration; weights and valid
    are (E,P). Shared endpoints (T,4) and boolean membership (R,T) permit a
    cell in multiple regions. Signed targets, compliance, constraint_valid and
    accumulated multipliers are (E,R). Padding disables the incident region.
    Empty regions and zero mass-weighted gradients give no multiplier update.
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
    if membership.ndim != 2 or membership.shape[1] != len(endpoints) or membership.dtype != np.bool_:
        raise ValueError('expected boolean region membership (R,T)')
    shape = (len(position), len(membership))
    if (rest_volume.shape != shape or compliance.shape != shape or constraint_valid.shape != shape
            or constraint_valid.dtype != np.bool_):
        raise ValueError('expected region parameters and boolean mask (E,R)')
    if rest_volume.dtype != position.dtype or compliance.dtype != position.dtype:
        raise TypeError('region parameters must match particle precision')

    regions = []
    for region, members in enumerate(membership):
        if not members.any():
            continue
        cells = endpoints[members]
        nodes, local = np.unique(cells, return_inverse=True)
        env = np.flatnonzero(constraint_valid[:, region] & valid[:, nodes].all(axis=1))
        target = rest_volume[env, region]
        softness = compliance[env, region]
        if not (np.isfinite(target).all() and np.isfinite(softness).all() and (softness >= 0).all()):
            raise ValueError('expected finite targets and finite nonnegative compliance')
        regions.append((region, env, nodes, local.reshape(cells.shape), target, softness / (dt * dt)))

    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(rest_volume)
    for _ in range(iterations):
        for region, env, nodes, cells, target, alpha in regions:
            index = np.ix_(env, nodes)
            points = projected[index]
            weights = inv_mass[index]
            volume, gradient = _geometry(points, cells)
            response = np.sum(weights * np.sum(gradient * gradient, axis=-1), axis=1)
            change = np.zeros_like(target)
            residual = target - volume - alpha * multiplier[env, region]
            np.divide(residual, response + alpha, out=change, where=response > 0)
            multiplier[env, region] += change
            scale = (weights * change[:, None])[..., None]
            np.add(points, scale * gradient, out=points, where=scale != 0)
            projected[index] = points
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return RegionVolumeStep(prediction.predicted_position, projected, recovered, multiplier)
