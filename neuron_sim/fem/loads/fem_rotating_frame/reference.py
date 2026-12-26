"""Consistent fictitious loads on linear tetrahedra in a moving frame."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.core.fem_mass_load.reference import fem_mass_load


class FemRotatingFrame(NamedTuple):
    translation: np.ndarray
    centrifugal: np.ndarray
    coriolis: np.ndarray
    euler: np.ndarray
    total_load: np.ndarray
    free_load: np.ndarray
    reaction: np.ndarray
    force: np.ndarray
    moment: np.ndarray


def fem_rotating_frame(
    reference, tets, density, position, velocity, origin, acceleration, omega, alpha,
    valid=True, fixed=False, moment_origin=None,
) -> FemRotatingFrame:
    """Integrate frame loads using reference density and current moment arms.

    All vectors use the instantaneous frame axes. Position and relative
    velocity are (env, node, 3); frame vectors broadcast to (env, 3).
    Acceleration is that of the frame origin. Density and valid broadcast
    to (env, tet), fixed to (env, node) or specify (env, node, 3) axes.
    Nodal loads include prescribed motion. Reaction balances just this
    load on prescribed axes. Force and moment (env, 3) include all nodes
    before reactions, about moment_origin (default: frame origin).
    """
    if position.ndim != 3 or position.shape[1:] != reference.shape or velocity.shape != position.shape:
        raise ValueError('expected matching position and velocity (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype or reference.dtype != dtype:
        raise TypeError('coordinates and velocity must share a float32 or float64 dtype')
    fixed = np.asarray(fixed)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')
    if fixed.ndim < 3:
        fixed = fixed[..., None]
    fixed = np.broadcast_to(fixed, position.shape)

    def vector(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), (len(position), 3))[:, None, :]

    def integrate(field):
        return fem_mass_load(reference, tets, density, field, valid, False).nodal_load

    radius = position - vector(origin)
    angular = vector(omega)
    translation = integrate(np.broadcast_to(-vector(acceleration), position.shape))
    centrifugal = integrate(-np.cross(angular, np.cross(angular, radius)))
    coriolis = integrate(-2 * np.cross(angular, velocity))
    euler = integrate(-np.cross(vector(alpha), radius))
    total = translation + centrifugal + coriolis + euler
    arm = radius if moment_origin is None else position - vector(moment_origin)
    return FemRotatingFrame(
        translation, centrifugal, coriolis, euler, total, np.where(fixed, 0, total),
        np.where(fixed, -total, 0), total.sum(axis=1), np.cross(arm, total).sum(axis=1),
    )
