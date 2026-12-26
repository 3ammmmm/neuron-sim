"""Consistent inertia of linear tetrahedra on the reference mesh."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.core.fem_tet_deformation import _edges


class FemConsistentMass(NamedTuple):
    volume: np.ndarray
    element_mass: np.ndarray
    valid: np.ndarray
    momentum: np.ndarray
    inertia: np.ndarray
    kinetic_energy: np.ndarray
    fixed_valid: np.ndarray


def run(reference, tets, density, velocity, acceleration, valid=True, fixed=False) -> FemConsistentMass:
    """Apply M to velocity and acceleration (env, node, 3), without eliminating fixed axes.

    Volume (tet,) is unsigned. Density and validity broadcast to (env, tet).
    Disabled or zero-volume elements are invalid and contribute zero mass and
    kinetic energy. Fixed broadcasts to (env, node, 3); fixed_valid marks
    prescribed components incident to positive mass, including zero actions.
    Inertia is +M a, and kinetic_energy is per environment and element.
    """
    if reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError('expected reference (node, 3)')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tets (tet, 4)')
    if np.any(tets < 0) or np.any(tets >= len(reference)):
        raise IndexError('tetrahedron node index out of bounds')
    if velocity.ndim != 3 or velocity.shape[1:] != reference.shape or acceleration.shape != velocity.shape:
        raise ValueError('expected matching velocity and acceleration (env, node, 3)')
    dtype = reference.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype or acceleration.dtype != dtype:
        raise TypeError('coordinates and fields must share a float32 or float64 dtype')
    valid = np.broadcast_to(valid, (len(velocity), len(tets)))
    fixed = np.broadcast_to(fixed, velocity.shape)
    if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean valid and fixed masks')
    density = np.broadcast_to(np.asarray(density, dtype=dtype), valid.shape)

    first, second, third = np.moveaxis(_edges(reference, tets), -1, 0)
    volume = np.abs(np.sum(first * np.cross(second, third), axis=-1)) / 6
    if not np.all(np.isfinite(volume)):
        raise ValueError('non-finite reference volume')
    valid = valid & (volume > 0)
    if np.any(valid & ((density < 0) | ~np.isfinite(density))):
        raise ValueError('expected finite nonnegative active density')
    mass = np.where(valid, density, 0) * volume
    env, elem = np.nonzero(mass > 0)
    nodes = (env[:, None], tets[elem])
    quarter_mass = mass[env, elem, None, None] / 4

    def apply(local):
        """Apply the local block m (I + 11ᵀ) / 20 and scatter its rows."""
        action = quarter_mass * ((local.sum(axis=1, keepdims=True) + local) / 5)
        assembled = np.zeros_like(velocity)
        np.add.at(assembled, nodes, action)
        return assembled, action

    speed = velocity[nodes]
    momentum, local_momentum = apply(speed)
    inertia, _ = apply(acceleration[nodes])
    energy = np.zeros_like(mass)
    energy[env, elem] = 0.5 * np.sum(speed * local_momentum, axis=(1, 2))
    supported = np.zeros(velocity.shape[:2], dtype=bool)
    supported[nodes] = True
    return FemConsistentMass(volume, mass, valid, momentum, inertia, energy, fixed & supported[..., None])
