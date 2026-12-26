"""Explicit heat balance on a reference mesh of linear tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.core.fem_boundary_mesh.reference import fem_boundary_mesh
from neuron_sim.fem.core.fem_tet_deformation import _edges


class FemHeatTransfer(NamedTuple):
    invalid_tets: np.ndarray
    faces: np.ndarray
    element_power: np.ndarray
    nodal_capacity: np.ndarray
    face_power: np.ndarray
    nodal_power: np.ndarray
    fixed_power: np.ndarray
    boundary_power: np.ndarray
    temperature: np.ndarray


def fem_heat_transfer(
    reference, tets, conductivity, heat_capacity, temperature, dt, *,
    heat_flux=0, convection=0, ambient=0, fixed=False,
) -> FemHeatTransfer:
    """Advance temperature (env, node) by one forward Euler step.

    Conductivity and volumetric heat capacity broadcast to (env, tet).
    Flux (positive inward), convection coefficient and ambient temperature
    broadcast to (env, face) in fem_boundary_mesh order. Zero-volume tets
    are excluded from both volume and surface integrals. dt is scalar or
    (env,). Boolean fixed nodes retain their input temperature, as do
    isolated nodes. All powers are positive for heat entering the body.

    invalid_tets (tet,) and faces (face, 3) are static. element_power
    (env, tet, 4) follows input corner order. nodal_power includes conduction
    and surface loads before thermostat reactions (fixed_power). boundary_power
    (env,) sums face_power and thermostat reactions.
    """
    mesh = fem_boundary_mesh(reference, tets, reference[None])
    if temperature.ndim != 2 or temperature.shape[1] != len(reference):
        raise ValueError('expected temperature (env, node)')
    dtype = reference.dtype
    if temperature.dtype != dtype:
        raise TypeError('temperature must match reference dtype')
    fixed = np.broadcast_to(fixed, temperature.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')
    nenv = len(temperature)
    active = ~mesh.degenerate_tets

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    conductivity = field(conductivity, (nenv, len(tets)))[:, active]
    heat_capacity = field(heat_capacity, (nenv, len(tets)))[:, active]
    face_shape = (nenv, len(mesh.faces))
    heat_flux = field(heat_flux, face_shape)
    convection = field(convection, face_shape)
    ambient = field(ambient, face_shape)
    dt = field(dt, (nenv,))
    if not all(np.isfinite(value).all() for value in (
        temperature, conductivity, heat_capacity, heat_flux, convection, ambient, dt,
    )):
        raise ValueError('expected finite thermal inputs')
    if np.any(heat_capacity <= 0) or any(np.any(value < 0) for value in (conductivity, convection, dt)):
        raise ValueError('expected positive heat capacity and nonnegative conductivity, convection and dt')

    order = np.argsort(tets[active], axis=1)
    nodes = np.take_along_axis(tets[active], order, axis=1)
    first, second, third = np.moveaxis(_edges(reference, nodes), -1, 0)
    normals = np.stack((np.cross(second, third), np.cross(third, first), np.cross(first, second)), axis=1)
    determinant = np.sum(first * normals[:, 0], axis=-1)
    volume = np.abs(determinant) / 6
    gradients = normals / determinant[:, None, None]
    local = temperature[:, nodes]
    gradient = np.einsum('bti,tij->btj', local[..., 1:] - local[..., :1], gradients)
    power = -(conductivity * volume)[..., None] * np.einsum('btj,tij->bti', gradient, gradients)
    power = np.concatenate((-power.sum(axis=-1, keepdims=True), power), axis=-1)
    element_power = np.zeros((nenv, len(tets), 4), dtype=dtype)
    element_power[:, active] = np.take_along_axis(power, np.argsort(order, axis=1)[None], axis=2)

    env = np.arange(nenv)[:, None, None]
    capacity = np.zeros_like(temperature)
    nodal_power = np.zeros_like(temperature)
    np.add.at(capacity, (env, nodes), (heat_capacity * volume / 4)[..., None])
    np.add.at(nodal_power, (env, nodes), power)

    difference = ambient[..., None] - temperature[:, mesh.faces]
    weighted = difference + difference.sum(axis=-1, keepdims=True)
    surface = mesh.area[..., None] * (heat_flux[..., None] / 3 + convection[..., None] * weighted / 12)
    np.add.at(nodal_power, (env, mesh.faces), surface)
    face_power = surface.sum(axis=-1)
    fixed_power = np.where(fixed, -nodal_power, 0)
    boundary_power = face_power.sum(axis=1) + fixed_power.sum(axis=1)
    updated = temperature.copy()
    free = ~fixed & (capacity > 0) & (dt[:, None] > 0)
    increment = np.divide(dt[:, None] * nodal_power, capacity, out=np.zeros_like(updated), where=free)
    updated[free] += increment[free]
    return FemHeatTransfer(
        mesh.degenerate_tets, mesh.faces, element_power, capacity, face_power,
        nodal_power, fixed_power, boundary_power, updated,
    )
