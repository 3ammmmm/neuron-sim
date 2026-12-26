"""Explicit heat exchange through weighted cloth/cable junctions."""

from typing import NamedTuple

import numpy as np


class ThermalSide(NamedTuple):
    point_temperature: np.ndarray
    point_heat_rate: np.ndarray
    node_heat_rate: np.ndarray
    temperature: np.ndarray


class ClothCableHeat(NamedTuple):
    cloth: ThermalSide
    cable: ThermalSide


def cloth_cable_heat(
    cloth_temperature, cable_temperature, bindings, weights, coordinate, length, conductivity,
    cloth_capacity, cable_capacity, dt, *, active=True,
) -> ClothCableHeat:
    """Exchange heat from the same pre-step (env, node) temperature fields.

    Each shared binding lists three cloth nodes and two directed cable ends.
    Cloth weights broadcast to (env, link, 3); segment coordinate (0 at start),
    junction length, conductance per length and active broadcast to (env, link).
    Inactive rows may contain padding and return zero point fields. Rates are
    positive into each side and include length but not dt (scalar or (env, 1)).
    Positive nodal heat capacities broadcast to the respective state shapes.
    Only the returned nodal temperatures are post-step.
    """
    dtype = cloth_temperature.dtype
    if dtype not in (np.float32, np.float64) or cable_temperature.dtype != dtype:
        raise TypeError('temperatures must share a float32 or float64 dtype')
    if (cloth_temperature.ndim != 2 or cable_temperature.ndim != 2
            or len(cloth_temperature) != len(cable_temperature)):
        raise ValueError('expected (env, node) temperatures with matching environment counts')
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 5 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (link, 5) bindings')
    shape = (len(cloth_temperature), len(bindings))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean active mask')
    env, link = np.nonzero(active)

    def field(value, target=shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), target)

    bary = field(weights, (*shape, 3))[active]
    fraction = field(coordinate)[active]
    if not np.all((bary >= 0) & (bary <= 1)) or np.any(abs(bary.sum(axis=1) - 1) > 3 * np.finfo(dtype).eps):
        raise ValueError('expected barycentric weights in [0, 1] summing to one')
    if not np.all((fraction >= 0) & (fraction <= 1)):
        raise ValueError('expected segment coordinate in [0, 1]')
    segment = np.stack((1 - fraction, fraction), axis=1)
    interval = field(dt, (shape[0], 1))
    span, conductance = field(length)[active], field(conductivity)[active]
    for value in (interval, span, conductance):
        if not np.all(np.isfinite(value) & (value >= 0)):
            raise ValueError('expected finite nonnegative dt, length and conductivity')

    def interpolate(temperature, nodes, basis):
        if np.any(nodes < 0) or np.any(nodes >= temperature.shape[1]):
            raise IndexError('active binding index out of range')
        point = np.zeros(shape, dtype=dtype)
        point[active] = (temperature[env[:, None], nodes] * basis).sum(axis=1)
        return point

    faces, edges = bindings[link, :3], bindings[link, 3:]
    cloth_point = interpolate(cloth_temperature, faces, bary)
    cable_point = interpolate(cable_temperature, edges, segment)
    rate = span * conductance * (cable_point[active] - cloth_point[active])

    def advance(temperature, capacity, nodes, basis, point, incoming):
        capacity = field(capacity, temperature.shape)
        if not np.all(np.isfinite(capacity) & (capacity > 0)):
            raise ValueError('expected finite positive nodal heat capacities')
        point_rate = np.zeros_like(point)
        point_rate[active] = incoming
        total = np.zeros_like(temperature)
        np.add.at(total, (env[:, None], nodes), basis * incoming[:, None])
        updated = temperature.copy()
        np.add(temperature, interval * total / capacity, out=updated, where=(total != 0) & (interval != 0))
        return ThermalSide(point, point_rate, total, updated)

    return ClothCableHeat(
        advance(cloth_temperature, cloth_capacity, faces, bary, cloth_point, rate),
        advance(cable_temperature, cable_capacity, edges, segment, cable_point, -rate),
    )
