"""Regional volume penalty for linear tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.core.fem_tet_deformation import _edges


class FemRegionPressure(NamedTuple):
    volume_ratio: np.ndarray
    reference_volume: np.ndarray
    strain: np.ndarray
    pressure: np.ndarray
    energy: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray


def assemble(reference, tets, current, region, bulk, valid=True) -> FemRegionPressure:
    """Assemble the negative gradient of 1/2 K V0 strain² per region.

    Static region (tet,) indexes bulk (region,). Only valid (env, tet)
    slots contribute to V0 and the V0-weighted mean of signed J - 1.
    Pressure is positive in compression. Empty regions and masked slots
    return zeros. Ratios are (env, tet), regional fields (env, region),
    and forces (env, tet, 4, 3) and (env, node, 3) in current coordinates.
    """
    if reference.ndim != 2 or reference.shape[1] != 3 or current.ndim != 3 or current.shape[1:] != reference.shape:
        raise ValueError('expected reference (node, 3) and current (env, node, 3)')
    dtype = reference.dtype
    if dtype not in (np.float32, np.float64) or current.dtype != dtype or bulk.dtype != dtype:
        raise TypeError('coordinates and bulk must share a float32 or float64 dtype')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices (tet, 4)')
    if np.any(tets < 0) or np.any(tets >= len(reference)):
        raise IndexError('tetrahedron node index out of bounds')
    if bulk.ndim != 1 or np.any(bulk < 0) or not np.all(np.isfinite(bulk)):
        raise ValueError('expected finite nonnegative bulk (region,)')
    if region.shape != (len(tets),) or region.dtype.kind not in 'iu':
        raise ValueError('expected integer region indices (tet,)')
    if np.any(region < 0) or np.any(region >= len(bulk)):
        raise IndexError('region index out of bounds')
    valid = np.broadcast_to(valid, (len(current), len(tets)))
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean validity')

    env, elem = np.nonzero(valid)
    first, second, third = np.moveaxis(_edges(reference, tets), -1, 0)
    det = np.sum(first * np.cross(second, third), axis=-1)
    weight = np.abs(det[elem]) / 6
    if np.any(weight == 0) or not np.all(np.isfinite(det)):
        raise ValueError('zero active or non-finite reference volume')

    nodes = (env[:, None], tets[elem])
    vertices = current[nodes]
    first, second, third = np.moveaxis(vertices[:, 1:] - vertices[:, :1], 1, 0)
    normal = np.cross(second, third)
    ratio = np.zeros(valid.shape, dtype=dtype)
    ratio[env, elem] = np.sum(first * normal, axis=-1) / det[elem]

    slots = (env, region[elem])
    volume = np.zeros((len(current), len(bulk)), dtype=dtype)
    strain = np.zeros_like(volume)
    np.add.at(volume, slots, weight)
    np.add.at(strain, slots, (weight / volume[slots]) * (ratio[env, elem] - 1))
    pressure = -bulk * strain
    energy = -0.5 * volume * pressure * strain

    cofactors = np.stack((normal, np.cross(third, first), np.cross(first, second)), axis=1)
    scale = pressure[slots] * np.sign(det[elem]) / 6
    local = np.zeros((*valid.shape, 4, 3), dtype=dtype)
    local[env, elem, 1:] = scale[:, None, None] * cofactors
    local[env, elem, 0] = -local[env, elem, 1:].sum(axis=1)
    nodal = np.zeros_like(current)
    np.add.at(nodal, nodes, local[env, elem])
    return FemRegionPressure(ratio, volume, strain, pressure, energy, local, nodal)
