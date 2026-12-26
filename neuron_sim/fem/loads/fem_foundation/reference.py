"""Distributed spring and dashpot loads on a triangular FEM boundary."""

from typing import NamedTuple

import numpy as np


class FemFoundation(NamedTuple):
    displacement: np.ndarray
    relative_velocity: np.ndarray
    traction: np.ndarray
    external_force: np.ndarray
    support_reaction: np.ndarray
    elastic_energy: np.ndarray
    dissipation: np.ndarray


def fem_foundation(
    faces, weights, area, position, velocity, support_reference, support_displacement,
    support_velocity, stiffness, damping,
) -> FemFoundation:
    """Integrate bilateral world-axis supports over fixed reference area.

    Each quadrature point has three global boundary node IDs and matching
    barycentric weights (point, 3). Repeat a face for multiple samples.
    area (point,) includes the quadrature weight. Nodal states have shape
    (env, node, 3). Support positions at rest, prescribed translations and
    velocities, and per-area coefficients broadcast to (env, point, 3).
    Set both coefficients to zero along each sliding direction.

    Displacement and velocity are relative to the moving support. Traction
    acts on the mesh; support_reaction is the opposite integrated force per
    point. Energy and dissipated power are totals per environment.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching nodal states (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise TypeError('expected matching float32 or float64 nodal states')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (point, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('boundary node index out of range')
    weights = np.asarray(weights, dtype=dtype)
    if weights.shape != faces.shape or np.any(weights < 0) or not np.all(
        np.abs(weights.sum(axis=1) - 1) <= 8 * np.finfo(dtype).eps
    ):
        raise ValueError('expected barycentric weights (point, 3)')

    shape = (len(position), len(faces), 3)

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    area = np.broadcast_to(np.asarray(area, dtype=dtype), (len(faces),))
    stiffness, damping = field(stiffness), field(damping)
    for value in (area, stiffness, damping):
        if not np.all(np.isfinite(value) & (value >= 0)):
            raise ValueError('expected finite nonnegative area, stiffness and damping')

    factors = weights[None, :, :, None]
    anchor = field(support_reference) + field(support_displacement)
    displacement = (position[:, faces] * factors).sum(axis=2) - anchor
    relative_velocity = (velocity[:, faces] * factors).sum(axis=2) - field(support_velocity)
    spring = stiffness * displacement
    dashpot = damping * relative_velocity
    traction = -spring - dashpot
    measure = area[None, :, None]
    point_force = measure * traction
    external_force = np.zeros_like(position)
    env = np.arange(len(position))[:, None, None]
    np.add.at(external_force, (env, faces), factors * point_force[:, :, None])
    energy = (measure * spring * displacement).sum(axis=(1, 2)) / 2
    dissipation = (measure * dashpot * relative_velocity).sum(axis=(1, 2))
    return FemFoundation(displacement, relative_velocity, traction, external_force, -point_force, energy, dissipation)
