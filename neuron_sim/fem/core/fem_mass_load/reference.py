"""Reference masses and consistent body loads for linear tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.core.fem_tet_deformation import _edges


class FemMassLoad(NamedTuple):
    volume: np.ndarray
    element_mass: np.ndarray
    nodal_mass: np.ndarray
    inv_mass: np.ndarray
    element_load: np.ndarray
    nodal_load: np.ndarray


def fem_mass_load(reference, tets, density, acceleration, valid, fixed) -> FemMassLoad:
    """Integrate nodal acceleration (env, node, 3) on the reference mesh.

    Volume (tet,) is geometric, independent of masks. Density and valid
    broadcast to (env, tet); fixed broadcasts to (env, node). Only active
    elements must have positive volume. Fixed nodes lose only inverse mass.
    Local loads (env, tet, 4, 3) follow each row of tets: the integral of
    N_i N_j is V/10 on the diagonal and V/20 off the diagonal.
    """
    if reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError('expected reference (node, 3)')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices (tet, 4)')
    if np.any(tets < 0) or np.any(tets >= len(reference)):
        raise IndexError('tetrahedron node index out of bounds')
    if acceleration.ndim != 3 or acceleration.shape[1:] != reference.shape:
        raise ValueError('expected acceleration (env, node, 3)')
    dtype = reference.dtype
    if dtype not in (np.float32, np.float64) or acceleration.dtype != dtype:
        raise TypeError('coordinates and acceleration must share a float32 or float64 dtype')
    nenv, nnode = acceleration.shape[:2]
    valid = np.broadcast_to(valid, (nenv, len(tets)))
    fixed = np.broadcast_to(fixed, (nenv, nnode))
    if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean valid and fixed masks')
    density = np.broadcast_to(np.asarray(density, dtype=dtype), valid.shape)

    first, second, third = np.moveaxis(_edges(reference, tets), -1, 0)
    volume = np.abs(np.sum(first * np.cross(second, third), axis=-1)) / 6
    env, elem = np.nonzero(valid)
    if not np.all(np.isfinite(volume)) or np.any(volume[elem] == 0):
        raise ValueError('zero active or non-finite reference volume')
    rho = density[env, elem]
    if np.any(rho < 0) or not np.all(np.isfinite(rho)):
        raise ValueError('expected finite nonnegative active density')

    mass = rho * volume[elem]
    element_mass = np.zeros(valid.shape, dtype=dtype)
    element_mass[env, elem] = mass
    nodes = (env[:, None], tets[elem])
    nodal_mass = np.zeros((nenv, nnode), dtype=dtype)
    np.add.at(nodal_mass, nodes, mass[:, None] / 4)
    inv_mass = np.zeros_like(nodal_mass)
    np.divide(1, nodal_mass, out=inv_mass, where=~fixed & (nodal_mass > 0))

    local = acceleration[nodes]
    weighted_acceleration = (local.sum(axis=1, keepdims=True) + local) / 5
    load = (mass[:, None, None] / 4) * weighted_acceleration
    element_load = np.zeros((*valid.shape, 4, 3), dtype=dtype)
    element_load[env, elem] = load
    nodal_load = np.zeros_like(acceleration)
    np.add.at(nodal_load, nodes, load)
    return FemMassLoad(volume, element_mass, nodal_mass, inv_mass, element_load, nodal_load)
