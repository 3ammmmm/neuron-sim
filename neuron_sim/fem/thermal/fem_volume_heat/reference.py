"""Tetrahedral conduction, surface exchange and prescribed volume loads."""

from itertools import combinations
from typing import NamedTuple

import numpy as np

from neuron_sim.fem.thermal.fem_volume_heat.static import BINDING as BINDING
from neuron_sim.fem.thermal.fem_surface_convection.reference import fem_surface_convection
from neuron_sim.fem.core.fem_tet_deformation import _edges
from neuron_sim.fem.core.fem_tet_deformation import run as deformation


class FemVolumeConduction(NamedTuple):
    gradient: np.ndarray
    flux: np.ndarray
    conducted_heat: np.ndarray
    surface_heat: np.ndarray
    nodal_heat: np.ndarray
    fixed_heat: np.ndarray
    temperature: np.ndarray


def fem_volume_conduction(reference, tets, faces, current, temperature, capacity, conductivity, dt,
                          active=True, fixed=False, ambient=0, coefficient=0, insulated=False) -> FemVolumeConduction:
    """Integrate material Fourier flux on reference tets and convection on current faces.

    Reference (node, 3), tets (tet, 4) and exterior faces (face, 3) are static.
    Current positions (env, node, 3) affect only face areas. Conductivity and
    active broadcast to (env, tet); inactive or degenerate cells and their faces
    contribute nothing. Failure does not expose new faces. Gradient and flux
    are (env, tet, 3). Other outputs, fixed and lumped capacity are (env, node).
    Step energies are positive into the body: nodal_heat precedes fixed_heat,
    the external energy needed to hold the input temperature. dt is per env.
    """
    if reference.ndim != 2 or reference.shape[1] != 3 or current.shape != (*temperature.shape, 3) or (
        temperature.ndim != 2 or temperature.shape[1] != len(reference)
    ):
        raise ValueError('expected reference (node, 3), current (env, node, 3), temperature (env, node)')
    dtype = reference.dtype
    if dtype not in (np.float32, np.float64) or current.dtype != dtype or temperature.dtype != dtype:
        raise TypeError('geometry and temperature must share float32 or float64 dtype')
    for indices, width in ((tets, 4), (faces, 3)):
        if indices.ndim != 2 or indices.shape[1] != width or indices.dtype.kind not in 'iu':
            raise ValueError(f'expected integer indices with {width} columns')
        if np.any(indices < 0) or np.any(indices >= len(reference)):
            raise IndexError('node index out of bounds')
    nenv = len(current)
    active = np.broadcast_to(active, (nenv, len(tets)))
    fixed = np.broadcast_to(fixed, temperature.shape)
    insulated = np.broadcast_to(insulated, (nenv, len(faces)))
    if any(mask.dtype != np.bool_ for mask in (active, fixed, insulated)):
        raise TypeError('expected boolean masks')
    capacity = np.broadcast_to(np.asarray(capacity, dtype=dtype), temperature.shape)
    conductivity = np.broadcast_to(np.asarray(conductivity, dtype=dtype), active.shape)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    if not all(np.isfinite(value).all() for value in (
        reference, current, temperature, capacity, dt, ambient, coefficient,
    )):
        raise ValueError('expected finite geometry and thermal fields')
    if np.any(capacity[~fixed] <= 0) or np.any(dt < 0):
        raise ValueError('expected positive free capacity and nonnegative dt')

    first, second, third = np.moveaxis(_edges(reference, tets), -1, 0)
    normals = np.stack((np.cross(second, third), np.cross(third, first), np.cross(first, second)), axis=1)
    determinant = np.sum(first * normals[:, 0], axis=-1)
    distinct = np.all(np.diff(np.sort(tets, axis=1), axis=1) != 0, axis=1)
    live = active & distinct & (determinant != 0)
    env, elem = np.nonzero(live)
    material = conductivity[env, elem]
    if not np.isfinite(material).all() or np.any(material < 0):
        raise ValueError('expected finite nonnegative conductivity')
    nodes = (env[:, None], tets[elem])
    local = temperature[nodes]
    basis = normals[elem] / determinant[elem, None, None]
    gradient = np.zeros((*active.shape, 3), dtype=dtype)
    gradient[env, elem] = np.einsum('ei,eij->ej', local[:, 1:] - local[:, :1], basis)
    flux = np.zeros_like(gradient)
    flux[env, elem] = -material[:, None] * gradient[env, elem]
    weight = dt[env] * (abs(determinant[elem]) / 6)
    heat = weight[:, None] * np.einsum('eij,ej->ei', basis, flux[env, elem])
    conducted = np.zeros_like(temperature)
    np.add.at(conducted, nodes, np.column_stack((-heat.sum(axis=1), heat)))

    surface = np.zeros_like(temperature)
    if len(faces):
        owners = {face: index for index in np.flatnonzero(distinct)
                  for face in combinations(sorted(tets[index]), 3)}
        owner = [owners.get(tuple(sorted(face)), -1) for face in faces]
        if -1 in owner:
            raise ValueError('expected tetrahedron faces')
        surface = fem_surface_convection(
            tets[distinct], faces, current, temperature, capacity, ambient, coefficient, dt,
            fixed=True, insulated=insulated | ~live[:, owner],
        ).nodal_heat
    net = conducted + surface
    reaction = np.where(fixed, -net, 0)
    updated = temperature.copy()
    moving = ~fixed & (net != 0)
    updated[moving] += net[moving] / capacity[moving]
    return FemVolumeConduction(gradient, flux, conducted, surface, net, reaction, updated)


class FemVolumeHeat(NamedTuple):
    reference_volume: np.ndarray
    current_volume: np.ndarray
    element_power: np.ndarray
    nodal_capacity: np.ndarray
    nodal_heat: np.ndarray
    fixed_heat: np.ndarray
    input_heat: np.ndarray
    cumulative_heat: np.ndarray
    delta_temperature: np.ndarray
    temperature: np.ndarray


def fem_volume_heat(
    reference, tets, current, heat_capacity, temperature, dt, *,
    source=0, corner_source=0, volume='reference', fixed=False, cumulative_heat=0,
) -> FemVolumeHeat:
    """Advance (env, node) temperature with prescribed volumetric power density.

    source (env, tet) adds to the linear interpolant of corner_source
    (env, tet, 4) in local node order. Both use either 'reference' or
    unsigned 'current' volume. Storage always uses heat_capacity (env, tet)
    per reference volume. Zero reference volume is invalid. Thermal parameters
    and boolean fixed (env, node) broadcast; dt and cumulative_heat are per env.

    reference_volume (tet,) and current_volume (env, tet) are geometric.
    element_power (env, tet, 4) includes the test function weight. nodal_heat
    is the step load before fixed_heat (positive into the body). input_heat
    sums source heat per env, excluding reactions; cumulative_heat adds it
    to the supplied history. All other outputs have temperature shape.
    """
    if volume not in ('reference', 'current'):
        raise ValueError('expected reference or current volume')
    _, reference_volume, jacobian = deformation(reference, tets, current)
    current_volume = reference_volume * np.abs(jacobian)
    dtype = reference.dtype
    nenv = len(current)
    if temperature.shape != (nenv, len(reference)):
        raise ValueError('expected temperature (env, node)')
    if temperature.dtype != dtype:
        raise TypeError('temperature must match reference dtype')
    fixed = np.broadcast_to(fixed, temperature.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    shape = (nenv, len(tets))
    heat_capacity = field(heat_capacity, shape)
    source = field(source, shape)
    corner_source = field(corner_source, (*shape, 4))
    dt = field(dt, (nenv,))
    history = field(cumulative_heat, (nenv,))
    if not all(np.isfinite(value).all() for value in (
        reference, current, current_volume, heat_capacity, temperature, source, corner_source, dt, history,
    )):
        raise ValueError('expected finite geometry and thermal inputs')
    if np.any(heat_capacity <= 0) or np.any(dt < 0):
        raise ValueError('expected positive heat capacity and nonnegative dt')

    measure = reference_volume if volume == 'reference' else current_volume
    weighted = (corner_source.sum(axis=-1, keepdims=True) + corner_source) / 5
    element_power = (measure / 4)[..., None] * (source[..., None] + weighted)
    env = np.arange(nenv)[:, None, None]
    capacity = np.zeros_like(temperature)
    power = np.zeros_like(temperature)
    np.add.at(capacity, (env, tets), (heat_capacity * reference_volume / 4)[..., None])
    np.add.at(power, (env, tets), element_power)
    nodal_heat = dt[:, None] * power
    input_heat = nodal_heat.sum(axis=1)
    fixed_heat = np.where(fixed, -nodal_heat, 0)
    delta = np.divide(nodal_heat, capacity, out=np.zeros_like(temperature), where=~fixed & (capacity > 0))
    updated = temperature.copy()
    np.add(temperature, delta, out=updated, where=delta != 0)
    return FemVolumeHeat(
        reference_volume, current_volume, element_power, capacity, nodal_heat, fixed_heat,
        input_heat, history + input_heat, delta, updated,
    )
