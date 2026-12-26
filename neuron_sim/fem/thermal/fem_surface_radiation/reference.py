"""One explicit Stefan-Boltzmann step on deformed tetrahedral boundaries."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.core.fem_boundary_mesh.reference import fem_boundary_mesh
from neuron_sim.fem.core.fem_tet_deformation import _edges


class FemSurfaceRadiation(NamedTuple):
    invalid_tets: np.ndarray
    faces: np.ndarray
    area: np.ndarray
    nodal_capacity: np.ndarray
    face_heat: np.ndarray
    nodal_heat: np.ndarray
    fixed_heat: np.ndarray
    environment_heat: np.ndarray
    boundary_heat: np.ndarray
    temperature: np.ndarray


def _integrate(local, ambient):
    """Area averages of N_i (ambient^4 - T^4) by degree-five triangle quadrature."""
    dtype = local.dtype
    inner = 0.4701420641051151
    outer = 0.10128650732345634
    corners = np.eye(3, dtype=dtype)
    basis = np.vstack((np.full(3, 1 / 3, dtype), inner + (1 - 3 * inner) * corners,
                       outer + (1 - 3 * outer) * corners))
    weights = np.array([0.225] + [0.13239415278850618] * 3 + [0.12593918054482715] * 3, dtype=dtype)
    surroundings = ambient[..., None]
    difference = (surroundings - local) @ basis.T
    surface = local @ basis.T
    flux = difference * (surroundings + surface) * (surroundings**2 + surface**2)
    return (flux * weights) @ basis


def fem_surface_radiation(
    reference, tets, current, heat_capacity, temperature, dt, *, emissivity, ambient, fixed=False,
) -> FemSurfaceRadiation:
    """Integrate heat in joules, using kelvin, metres and seconds.

    Volumetric heat_capacity broadcasts to (env, tet) on the reference mesh.
    ambient and emissivity broadcast to (env, face) in fem_boundary_mesh order.
    temperature and boolean fixed refer to volume nodes (env, node); dt is
    scalar or (env,). Zero-volume reference tets contribute nothing.

    face_heat and assembled nodal_heat are positive inward, before thermostat
    reactions fixed_heat. environment_heat is the opposite radiative exchange;
    boundary_heat is net heat retained by the body, both per environment.
    """
    mesh = fem_boundary_mesh(reference, tets, current)
    dtype = reference.dtype
    if temperature.shape != current.shape[:2]:
        raise ValueError('expected temperature (env, node)')
    if temperature.dtype != dtype:
        raise TypeError('temperature must match coordinate dtype')
    fixed = np.broadcast_to(fixed, temperature.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    active = ~mesh.degenerate_tets
    heat_capacity = field(heat_capacity, (len(current), len(tets)))[:, active]
    ambient = field(ambient, mesh.area.shape)
    emissivity = field(emissivity, mesh.area.shape)
    dt = field(dt, (len(current),))
    for value in (temperature, ambient, emissivity, dt, heat_capacity):
        if not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError('expected finite nonnegative thermal inputs')
    if np.any(emissivity > 1) or np.any(heat_capacity == 0):
        raise ValueError('expected emissivity <= 1 and positive volumetric heat capacity')

    nodes = np.sort(tets[active], axis=1)
    first, second, third = np.moveaxis(_edges(reference, nodes), -1, 0)
    volume = np.abs(np.sum(first * np.cross(second, third), axis=-1)) / 6
    env = np.arange(len(current))[:, None, None]
    capacity = np.zeros_like(temperature)
    np.add.at(capacity, (env, nodes), (volume * heat_capacity / 4)[..., None])

    factor = 5.670374419e-8 * emissivity * mesh.area * dt[:, None]
    local = factor[..., None] * _integrate(temperature[:, mesh.faces], ambient)
    face_heat = local.sum(axis=-1)
    nodal_heat = np.zeros_like(temperature)
    np.add.at(nodal_heat, (env, mesh.faces), local)
    fixed_heat = np.where(fixed, -nodal_heat, 0)
    environment_heat = -face_heat.sum(axis=1)
    retained = nodal_heat + fixed_heat
    updated = temperature.copy()
    free = (capacity > 0) & (retained != 0)
    updated[free] += retained[free] / capacity[free]
    return FemSurfaceRadiation(
        mesh.degenerate_tets, mesh.faces, mesh.area, capacity, face_heat, nodal_heat,
        fixed_heat, environment_heat, retained.sum(axis=1), updated,
    )
