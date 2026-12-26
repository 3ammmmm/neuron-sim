"""Explicit mixed displacement/pressure rounds for linear tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.core.fem_green_strain.reference import fem_green_strain
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


class FemMixedPressure(NamedTuple):
    volume_ratio: np.ndarray
    pressure_residual: np.ndarray
    deviatoric_piola: np.ndarray
    pressure_piola: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray
    pressure: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def fem_mixed_pressure(
    reference, tets, position, velocity, pressure, bulk, shear, inv_mass, dt, rounds=1, valid=True, fixed=False,
) -> FemMixedPressure:
    """Return last pre-update assembly and the three post-update states.

    Each (env, tet) starts at the supplied pressure (positive in compression).
    Mixed energy per reference volume is mu*dev(E):dev(E) - p*(J-1) - p²/(2K),
    with Green strain E, signed J, shear mu >= 0 and bulk K > 0 per tet.
    Each round uses the old p for forces and half-relaxes the volume equation
    r = V0*(J-1+p/K) by p -= K*r/(2*V0). Nodes take one symplectic Euler
    step of length dt with inverse mass broadcast to (env, node).

    All reference tets must be nonsingular. Invalid (env, tet) slots have
    zero assembly and pressure. Fixed (env, node) or (env, node, 3) entries
    retain position and velocity, but nodal forces include support loads.
    """
    dtype = position.dtype
    shape = (len(position), len(tets))
    if position.ndim != 3 or velocity.shape != position.shape or pressure.shape != shape:
        raise ValueError('expected nodal states (env, node, 3) and pressure (env, tet)')
    if any(field.dtype != dtype for field in (velocity, pressure, bulk, shear)):
        raise TypeError('states and moduli must share coordinate dtype')
    if bulk.shape != (len(tets),) or shear.shape != bulk.shape:
        raise ValueError('expected bulk and shear (tet,)')
    if not (np.isfinite(bulk).all() and np.isfinite(shear).all()) or np.any(bulk <= 0) or np.any(shear < 0):
        raise ValueError('expected finite positive bulk and nonnegative shear')
    if isinstance(rounds, bool) or not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError('expected a positive integer round count')
    dt = np.asarray(dt, dtype=dtype)
    inv_mass = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), position.shape[:2])
    if dt.ndim or not np.isfinite(dt) or dt <= 0 or not np.isfinite(inv_mass).all() or np.any(inv_mass < 0):
        raise ValueError('expected finite positive dt and nonnegative inverse masses')
    valid = np.broadcast_to(valid, shape)
    fixed = np.asarray(fixed)
    if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean valid and fixed masks')
    fixed = np.broadcast_to(fixed[..., None] if fixed.ndim < 3 else fixed, position.shape)
    pressure = np.where(valid, pressure, 0)
    active = np.zeros(position.shape[:2], dtype=bool)
    env, elem = np.nonzero(valid)
    active[env[:, None], tets[elem]] = True
    identity = np.eye(3, dtype=dtype)
    for _ in range(rounds):
        coordinates = np.where(active[..., None], position, 0)
        gradient, volume, ratio = tet_gradients(reference, tets, coordinates)
        gradient[~valid] = 0
        ratio[~valid] = 0
        strain = fem_green_strain(gradient, valid)
        mean = np.trace(strain, axis1=-2, axis2=-1) / 3
        second_piola = (2 * shear)[..., None, None] * (strain - mean[..., None, None] * identity)
        deviatoric = gradient @ second_piola
        first, second, third = np.moveaxis(gradient, -1, 0)
        cofactor = np.stack((np.cross(second, third), np.cross(third, first), np.cross(first, second)), axis=-1)
        hydrostatic = -pressure[..., None, None] * cofactor
        residual = np.where(valid, volume * (ratio - 1 + pressure / bulk), 0)
        local = fem_element_force(reference, tets, deviatoric + hydrostatic, valid)
        nodal = np.zeros_like(position)
        np.add.at(nodal, (slice(None), tets), local)

        pressure = pressure - 0.5 * bulk * (residual / volume)
        velocity = np.where(fixed, velocity, velocity + dt * inv_mass[..., None] * nodal)
        position = np.where(fixed, position, position + dt * velocity)

    return FemMixedPressure(ratio, residual, deviatoric, hydrostatic, local, nodal, pressure, position, velocity)
