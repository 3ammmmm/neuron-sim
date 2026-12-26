"""Current-area heat flux and prescribed nodal temperatures on a tetrahedral mesh."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.fem.loads.fem_surface_load.reference import _boundary


class FemThermalBoundary(NamedTuple):
    face_power: np.ndarray
    surface_power: np.ndarray
    nodal_power: np.ndarray
    temperature: np.ndarray
    reaction_heat: np.ndarray
    unabsorbed_heat: np.ndarray
    boundary_heat: np.ndarray


def fem_thermal_boundary(
    tets, faces, position, heat_flux, conduction_power, nodal_capacity, temperature, fixed, target_temperature, dt,
) -> FemThermalBoundary:
    """Advance (env, node) temperatures using current position (env, node, 3).

    Flux density broadcasts to (env, face), positive inward, zero to disable.
    Declare exterior triangles once; shared faces carry zero power. Nodal
    fields broadcast to temperature.shape, dt to (env,). Supply conduction
    without surface loads. nodal_power includes surface_power before reactions.

    Fixed nodes reach their target even at zero dt. reaction_heat is energy
    supplied to the node by the constraint. Free zero-capacity nodes retain
    temperature and report their signed input as unabsorbed_heat. Per-env
    boundary_heat includes face and constraint heat but not conduction.
    """
    if position.ndim != 3 or position.shape[2] != 3 or temperature.shape != position.shape[:2]:
        raise ValueError('expected position (env, node, 3) and temperature (env, node)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or temperature.dtype != dtype:
        raise TypeError('position and temperature must share a float32 or float64 dtype')
    nenv, nnode = temperature.shape
    for indices, width in ((tets, 4), (faces, 3)):
        if indices.ndim != 2 or indices.shape[1] != width or indices.dtype.kind not in 'iu':
            raise ValueError(f'expected integer indices with {width} columns')
        if np.any(indices < 0) or np.any(indices >= nnode):
            raise IndexError('node index out of bounds')

    def field(value, shape=temperature.shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    fixed = np.broadcast_to(fixed, temperature.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')
    target = field(target_temperature)
    capacity = field(nodal_capacity)
    conduction = field(conduction_power)
    flux = field(heat_flux, (nenv, len(faces)))
    step = field(dt, (nenv,))[:, None]
    inputs = position, temperature, target[fixed], capacity, conduction, flux, step
    if not all(np.isfinite(value).all() for value in inputs):
        raise ValueError('expected finite thermal inputs')
    if np.any(capacity < 0) or np.any(step < 0):
        raise ValueError('expected nonnegative nodal capacity and dt')

    selected, _ = _boundary(tets, faces)
    nodes = faces[selected]
    first, second, third = np.moveaxis(position[:, nodes], 2, 0)
    area = norm(np.cross(second - first, third - first)) / 2
    face_power = np.zeros_like(flux)
    face_power[:, selected] = flux[:, selected] * area
    surface_power = np.zeros_like(temperature)
    env = np.arange(nenv)[:, None, None]
    np.add.at(surface_power, (env, nodes), face_power[:, selected, None] / 3)

    nodal_power = conduction + surface_power
    heat = step * nodal_power
    updated = temperature.copy()
    free = ~fixed & (capacity > 0) & (step > 0)
    updated[free] += heat[free] / capacity[free]
    updated[fixed] = target[fixed]
    reaction = np.zeros_like(temperature)
    reaction[fixed] = capacity[fixed] * (target[fixed] - temperature[fixed]) - heat[fixed]
    unabsorbed = np.where(~fixed & (capacity == 0), heat, 0)
    boundary_heat = step[:, 0] * face_power.sum(axis=1) + reaction.sum(axis=1)
    return FemThermalBoundary(face_power, surface_power, nodal_power, updated, reaction, unabsorbed, boundary_heat)
