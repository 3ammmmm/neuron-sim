"""Step-integrated plastic heating for linear hardening J2 tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.core.fem_tet_deformation import _edges


class FemPlasticHeat(NamedTuple):
    invalid_tets: np.ndarray
    plastic_work: np.ndarray
    element_heat: np.ndarray
    unconverted_work: np.ndarray
    nodal_capacity: np.ndarray
    nodal_heat: np.ndarray
    fixed_heat: np.ndarray
    temperature_increment: np.ndarray
    temperature: np.ndarray


def fem_plastic_heat(
    reference, tets, previous_equivalent_plastic_strain, equivalent_plastic_strain,
    yield_stress, hardening, heat_fraction, heat_capacity, temperature, *, valid=True, fixed=False,
) -> FemPlasticHeat:
    """Integrate V (yield_stress + hardening * p) dp between J2 plasticity histories.

    Both accumulated histories (env, tet) and temperature (env, node) share
    the float32/64 dtype of reference (node, 3). Material fields, including
    volumetric heat capacity, and valid broadcast to (env, tet). Frozen
    (valid=False) and zero-volume elements contribute neither work nor
    capacity. An elastic element remains valid with unchanged history.
    Heat is energy per step, not power. Fixed nodes retain their temperature;
    fixed_heat is the signed energy supplied by the thermostat (negative
    for removal), separate from nodal_heat.
    """
    if reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError('expected reference (node, 3)')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices (tet, 4)')
    if np.any(tets < 0) or np.any(tets >= len(reference)):
        raise IndexError('tetrahedron node index out of bounds')
    if temperature.ndim != 2 or temperature.shape[1] != len(reference):
        raise ValueError('expected temperature (env, node)')
    shape = (len(temperature), len(tets))
    histories = (previous_equivalent_plastic_strain, equivalent_plastic_strain)
    if any(history.shape != shape for history in histories):
        raise ValueError('expected histories (env, tet)')
    dtype = reference.dtype
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in (*histories, temperature)):
        raise TypeError('expected matching float32 or float64 coordinates, histories and temperature')
    valid = np.broadcast_to(valid, shape)
    fixed = np.broadcast_to(fixed, temperature.shape)
    if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean valid and fixed masks')

    nodes = np.sort(tets, axis=1)
    first, second, third = np.moveaxis(_edges(reference, nodes), -1, 0)
    volume = np.abs(np.sum(first * np.cross(second, third), axis=-1)) / 6
    if not np.isfinite(volume).all() or not np.isfinite(temperature).all():
        raise ValueError('expected finite volumes and temperatures')
    invalid = (volume == 0) | np.any(nodes[:, 1:] == nodes[:, :-1], axis=1)
    env, elem = np.nonzero(valid & ~invalid)

    def active(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)[env, elem]

    old, new = (active(history) for history in histories)
    strength, slope, fraction, capacity = map(active, (yield_stress, hardening, heat_fraction, heat_capacity))
    if not all(np.isfinite(field).all() for field in (old, new, strength, slope, fraction, capacity)):
        raise ValueError('expected finite active material and history')
    if np.any((old < 0) | (new < old) | (strength < 0) | (slope < 0)):
        raise ValueError('expected nondecreasing nonnegative history and nonnegative strength and hardening')
    if np.any((fraction < 0) | (fraction > 1) | (capacity <= 0)):
        raise ValueError('expected heat fraction in [0, 1] and positive heat capacity')

    work = np.zeros(shape, dtype=dtype)
    heat = np.zeros_like(work)
    mean_strength = strength + slope * (old + new) * 0.5
    work[env, elem] = volume[elem] * mean_strength * (new - old)
    heat[env, elem] = fraction * work[env, elem]
    indices = (env[:, None], nodes[elem])
    nodal_capacity = np.zeros_like(temperature)
    nodal_heat = np.zeros_like(temperature)
    np.add.at(nodal_capacity, indices, (capacity * volume[elem] / 4)[:, None])
    np.add.at(nodal_heat, indices, heat[env, elem, None] / 4)
    fixed_heat = np.where(fixed, -nodal_heat, 0)
    increment = np.zeros_like(temperature)
    free = ~fixed & (nodal_capacity > 0) & (nodal_heat > 0)
    np.divide(nodal_heat, nodal_capacity, out=increment, where=free)
    updated = temperature.copy()
    updated[free] += increment[free]
    return FemPlasticHeat(invalid, work, heat, work - heat, nodal_capacity, nodal_heat, fixed_heat, increment, updated)
