"""Material damping work and lumped heating of linear tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.core.fem_tet_deformation import _edges
from neuron_sim.fem.material.fem_viscous_force.reference import fem_viscous_force


class FemDampingHeat(NamedTuple):
    valid: np.ndarray
    strain_rate: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray
    dissipation_power: np.ndarray
    dissipated_work: np.ndarray
    element_heat: np.ndarray
    unconverted: np.ndarray
    nodal_heat: np.ndarray
    temperature: np.ndarray


def fem_damping_heat(
    reference, tets, current, velocity, bulk, shear, conversion, nodal_capacity, temperature, dt, valid=True,
) -> FemDampingHeat:
    """Advance (env, node) temperatures from one frozen mechanical frame.

    Viscosities, conversion and valid broadcast to (tet,), (env, tet) and
    (env, tet), respectively. Zero reference volumes are always inactive.
    Material power is V0 S:dE/dt, positive for dissipation. Work, heat and
    unconverted loss are energies per (env, tet) over scalar or (env,) dt.
    Each corner receives one quarter of the heat. Already lumped capacities
    broadcast to (env, node) and must be positive wherever heat is deposited.
    """
    if reference.ndim != 2 or reference.shape[1] != 3 or current.ndim != 3 or current.shape[1:] != reference.shape:
        raise ValueError('expected reference (node, 3) and current (env, node, 3)')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices (tet, 4)')
    if np.any(tets < 0) or np.any(tets >= len(reference)):
        raise IndexError('tetrahedron node index out of bounds')
    if temperature.shape != current.shape[:2]:
        raise ValueError('expected temperature (env, node)')
    dtype = reference.dtype
    if temperature.dtype != dtype:
        raise TypeError('temperature must match reference dtype')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    first, second, third = np.moveaxis(_edges(reference, tets), -1, 0)
    volume = np.abs(np.sum(first * np.cross(second, third), axis=-1)) / 6
    if not np.isfinite(volume).all():
        raise ValueError('expected finite reference volumes')
    valid = np.broadcast_to(valid, (len(current), len(tets)))
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean validity')
    valid = valid & (volume > 0)
    used = valid.any(axis=0)
    bulk = field(bulk, volume.shape)[used]
    shear = field(shear, volume.shape)[used]
    fraction = np.where(valid, field(conversion, valid.shape), 0)
    capacity = field(nodal_capacity, temperature.shape)
    step = field(dt, (len(current),))[:, None]
    if not all(np.isfinite(value).all() for value in (bulk, shear, fraction, capacity, temperature, step)):
        raise ValueError('expected finite material and thermal inputs')
    if np.any((fraction < 0) | (fraction > 1)):
        raise ValueError('conversion must lie in [0, 1]')
    if any(np.any(value < 0) for value in (bulk, shear, capacity, step)):
        raise ValueError('expected nonnegative viscosities, capacities and dt')

    forces = fem_viscous_force(reference, tets[used], current, velocity, bulk, shear, valid[:, used])
    rate = np.zeros((*valid.shape, 3, 3), dtype=dtype)
    local = np.zeros((*valid.shape, 4, 3), dtype=dtype)
    rate[:, used] = forces.strain_rate
    local[:, used] = forces.element_force
    trace = np.trace(forces.strain_rate, axis1=-2, axis2=-1)
    deviator = forces.strain_rate - (trace / 3)[..., None, None] * np.eye(3, dtype=dtype)
    power = np.zeros(valid.shape, dtype=dtype)
    power[:, used] = volume[used] * (bulk * trace**2 + 2 * shear * np.sum(deviator**2, axis=(-2, -1)))
    work = power * step
    heat = fraction * work
    nodal_heat = np.zeros_like(temperature)
    np.add.at(nodal_heat, (slice(None), tets), heat[..., None] / 4)
    heated = nodal_heat > 0
    if np.any(heated & (capacity == 0)):
        raise ValueError('heated nodes require positive capacity')
    updated = temperature.copy()
    updated[heated] += nodal_heat[heated] / capacity[heated]
    loss = (1 - fraction) * work
    return FemDampingHeat(valid, rate, local, forces.nodal_force, power, work, heat, loss, nodal_heat, updated)
