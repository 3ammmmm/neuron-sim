"""Temperature-banded small-strain creep with explicit heat recovery."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.thermal.fem_thermal_creep.static import BINDING as BINDING
from neuron_sim.fem.material.fem_creep.reference import fem_creep
from neuron_sim.fem.thermal.fem_surface_convection.reference import fem_surface_convection


class FemThermalCreep(NamedTuple):
    element_temperature: np.ndarray
    band: np.ndarray
    creep_strain: np.ndarray
    elastic_strain: np.ndarray
    stress: np.ndarray
    dissipation: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray
    element_heat: np.ndarray
    creep_heat: np.ndarray
    area: np.ndarray
    face_heat: np.ndarray
    surface_heat: np.ndarray
    nodal_heat: np.ndarray
    environment_heat: np.ndarray
    support_heat: np.ndarray
    temperature: np.ndarray


def fem_thermal_creep(reference, tets, current, creep_strain, temperature, capacity, material_id,
                      thresholds, parameters, fraction, faces, ambient, coefficient, dt, substeps,
                      valid=True, fixed=False, insulated=False) -> FemThermalCreep:
    """Advance history and temperature at prescribed positions, without mutating inputs.

    Integer material_id (tet,) selects a table (material, band, 3) of bulk,
    shear and mobility. Shared ascending thresholds start the next band at
    equality. Freeze the four-node mean and parameters for all creep substeps.
    Use a scalar dt and positive substeps. Valid and recovery fraction broadcast
    to (env, tet); invalid elements freeze history, not surface exchange.

    Surface convection boundary data use old temperatures and current areas. Step energies
    are positive into the named recipient. Each corner gets 1/4 of element_heat;
    fixed nodes pass their net heat to the support instead of storing it.
    """
    dtype = current.dtype
    shape = (len(current), len(tets))
    if not len(current) or creep_strain.shape != (*shape, 3, 3):
        raise ValueError('expected nonempty batch and history (env, tet, 3, 3)')
    thresholds = np.asarray(thresholds, dtype=dtype)
    parameters = np.asarray(parameters, dtype=dtype)
    material_id = np.asarray(material_id)
    if thresholds.ndim != 1 or not np.isfinite(thresholds).all() or np.any(np.diff(thresholds) <= 0):
        raise ValueError('expected finite increasing thresholds')
    if parameters.ndim != 3 or parameters.shape[1:] != (len(thresholds) + 1, 3):
        raise ValueError('expected parameters (material, band, 3)')
    if not np.isfinite(parameters).all() or np.any(parameters < 0):
        raise ValueError('expected finite nonnegative material parameters')
    if material_id.shape != (len(tets),) or material_id.dtype.kind not in 'iu':
        raise ValueError('expected integer material_id (tet,)')
    if np.any(material_id < 0) or np.any(material_id >= len(parameters)):
        raise ValueError('material_id out of bounds')
    fraction = np.broadcast_to(np.asarray(fraction, dtype=dtype), shape)
    valid = np.broadcast_to(valid, shape)
    fixed = np.broadcast_to(fixed, temperature.shape)
    capacity = np.broadcast_to(np.asarray(capacity, dtype=dtype), temperature.shape)
    if not np.all((fraction >= 0) & (fraction <= 1)):
        raise ValueError('expected recovery fraction in [0, 1]')
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')
    if not np.isfinite(temperature).all() or not np.all(np.isfinite(capacity[~fixed]) & (capacity[~fixed] > 0)):
        raise ValueError('expected finite temperature and positive finite free capacity')

    surface = fem_surface_convection(tets, faces, current, temperature, capacity, ambient, coefficient,
                                     dt, fixed=True, insulated=insulated)
    element_temperature = temperature[:, tets].mean(axis=-1)
    band = np.searchsorted(thresholds, element_temperature, side='right')
    rows = []
    for env, indices in enumerate(band):
        bulk, shear, mobility = parameters[material_id, indices].T
        row = slice(env, env + 1)
        rows.append(fem_creep(reference, tets, current[row], creep_strain[row], bulk, shear, mobility,
                              dt, substeps, valid[row]))
    history, elastic, stress, dissipation, local, nodal = (np.concatenate(field) for field in zip(*rows, strict=True))
    element_heat = fraction * dissipation
    creep_heat = np.zeros_like(temperature)
    np.add.at(creep_heat, (slice(None), tets), element_heat[..., None] / 4)
    nodal_heat = creep_heat + surface.nodal_heat
    support_heat = np.where(fixed, nodal_heat, 0)
    updated = temperature.copy()
    changing = ~fixed & (nodal_heat != 0)
    updated[changing] += nodal_heat[changing] / capacity[changing]
    return FemThermalCreep(element_temperature, band, history, elastic, stress, dissipation, local, nodal,
                           element_heat, creep_heat, surface.area, surface.face_heat, surface.nodal_heat,
                           nodal_heat, surface.environment_heat, support_heat, updated)
