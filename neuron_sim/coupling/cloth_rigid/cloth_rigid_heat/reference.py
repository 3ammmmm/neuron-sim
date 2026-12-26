"""Explicit heat exchange between attached cloth triangles and rigid bodies."""

from typing import NamedTuple

import numpy as np


class ClothRigidHeat(NamedTuple):
    binding_heat: np.ndarray
    node_heat: np.ndarray
    body_heat: np.ndarray
    temperature: np.ndarray
    body_temperature: np.ndarray


class ClothRigidHeatFixed(NamedTuple):
    binding_heat: np.ndarray
    node_heat: np.ndarray
    body_heat: np.ndarray
    temperature: np.ndarray
    body_temperature: np.ndarray
    node_fixed_heat: np.ndarray
    body_fixed_heat: np.ndarray


def cloth_rigid_heat(
    position, temperature, capacity, body_temperature, body_capacity,
    bindings, weight, resistance, dt, *, active=True, node_fixed=None, body_fixed=None,
) -> ClothRigidHeat | ClothRigidHeatFixed:
    """Exchange heat using one centroid sample per attached face side.

    position is (env, node, 3); temperatures are (env, node) and (env, body).
    Positive total capacities broadcast to their temperatures, dt to (env,).
    Each binding lists three nodes and a body. Repeat a face for its other
    side. Contact fraction [0, 1], positive area-specific resistance and
    boolean active broadcast to (env, binding). Inactive rows allow padding.
    Binding heat is positive into cloth and shared equally among its nodes.
    Node and body heats are signed gains over dt, before capacity division.

    Omit both masks for the original five-field result. Supplying either
    boolean mask (broadcast to its temperature shape) also returns
    node_fixed_heat and body_fixed_heat. Held entries retain their input
    temperatures and receive external heat opposite to their net gain.
    Unmasked entries are free and receive no external heat.
    """
    result = cloth_rigid_heat_fixed(
        position, temperature, capacity, body_temperature, body_capacity,
        bindings, weight, resistance, dt, active=active,
        node_fixed=False if node_fixed is None else node_fixed,
        body_fixed=False if body_fixed is None else body_fixed,
    )
    if node_fixed is not None or body_fixed is not None:
        return result
    return ClothRigidHeat(*result[:5])


def cloth_rigid_heat_fixed(
    position, temperature, capacity, body_temperature, body_capacity,
    bindings, weight, resistance, dt, *, active=True, node_fixed=False, body_fixed=False,
) -> ClothRigidHeatFixed:
    """Exchange as in cloth_rigid_heat, holding selected entry temperatures.

    Boolean node_fixed and body_fixed broadcast to (env, node) and (env, body)
    each step. All capacities must remain finite and positive. The first five
    fields retain their order; exchange heats exclude thermostat contributions.
    node_fixed_heat and body_fixed_heat have the respective temperature shapes:
    external energy supplied over dt (positive inward), opposite to the net
    exchange gain on held entries and zero elsewhere.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or temperature.dtype != dtype or body_temperature.dtype != dtype:
        raise TypeError('expected matching float32 or float64 states')
    if (temperature.ndim != 2 or position.shape != (*temperature.shape, 3)
            or body_temperature.ndim != 2 or len(body_temperature) != len(temperature)):
        raise ValueError('inconsistent node or body state shapes')
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 4 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (binding, 4) indices')
    shape = (len(position), len(bindings))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean active mask')

    def field(value, target):
        return np.broadcast_to(np.asarray(value, dtype=dtype), target)

    capacity = field(capacity, temperature.shape)
    body_capacity = field(body_capacity, body_temperature.shape)
    dt = field(dt, (len(position),))
    weight = field(weight, shape)[active]
    resistance = field(resistance, shape)[active]
    if not all(np.isfinite(value).all() for value in (
        position, temperature, body_temperature, capacity, body_capacity, dt, weight, resistance,
    )):
        raise ValueError('expected finite inputs')
    if np.any(capacity <= 0) or np.any(body_capacity <= 0) or np.any(resistance <= 0):
        raise ValueError('expected positive capacities and resistance')
    if np.any(dt < 0) or np.any((weight < 0) | (weight > 1)):
        raise ValueError('expected nonnegative dt and weight in [0, 1]')

    env, row = np.nonzero(active)
    nodes, bodies = bindings[row, :3], bindings[row, 3]
    if (np.any(nodes < 0) or np.any(nodes >= temperature.shape[1])
            or np.any(bodies < 0) or np.any(bodies >= body_temperature.shape[1])):
        raise IndexError('active binding index out of range')
    if np.any(np.diff(np.sort(nodes, axis=1), axis=1) == 0):
        raise ValueError('expected three distinct face vertices')
    vertices = (env[:, None], nodes)
    targets = (env, bodies)
    first, second, third = np.moveaxis(position[vertices], 1, 0)
    area = np.linalg.norm(np.cross(second - first, third - first), axis=1) / 2
    gap = (body_temperature[targets][:, None] - temperature[vertices]).mean(axis=1)
    heat = dt[env] * area * weight / resistance * gap
    binding_heat = np.zeros(shape, dtype=dtype)
    binding_heat[active] = heat
    node_heat = np.zeros_like(temperature)
    body_heat = np.zeros_like(body_temperature)
    np.add.at(node_heat, vertices, heat[:, None] / 3)
    np.add.at(body_heat, targets, -heat)

    def advance(old, gain, total_capacity, fixed):
        fixed = np.broadcast_to(fixed, old.shape)
        if fixed.dtype != np.bool_:
            raise TypeError('expected boolean fixed mask')
        supply = np.negative(gain, out=np.zeros_like(old), where=fixed)
        moving = ~fixed & (gain != 0)
        updated = old.copy()
        np.divide(gain, total_capacity, out=updated, where=moving)
        np.add(old, updated, out=updated, where=moving)
        return updated, supply

    nodes_next, node_supply = advance(temperature, node_heat, capacity, node_fixed)
    bodies_next, body_supply = advance(body_temperature, body_heat, body_capacity, body_fixed)
    return ClothRigidHeatFixed(binding_heat, node_heat, body_heat, nodes_next, bodies_next, node_supply, body_supply)
