"""Explicit heat exchange between embedded tetrahedral points and PBD anchors."""

from typing import NamedTuple

import numpy as np


class FemPbdHeat(NamedTuple):
    fem_temperature: np.ndarray
    pbd_temperature: np.ndarray
    fem_heat: np.ndarray
    pbd_heat: np.ndarray
    fem_fixed_heat: np.ndarray
    pbd_fixed_heat: np.ndarray
    fem_anchor: np.ndarray
    pbd_anchor: np.ndarray
    heat: np.ndarray
    active: np.ndarray


def fem_pbd_heat(timestep, fem_temperature, fem_capacity, pbd_temperature, pbd_capacity,
                 tets, tet_valid, owner, fem_weights, particles, pbd_weights, resistance, connection_valid,
                 *, fem_fixed=False, pbd_fixed=False, fem_heat_limit=np.inf, pbd_heat_limit=np.inf) -> FemPbdHeat:
    """Advance (E,N) temperatures with total nodal capacities in J/K.

    Use tets (T,4), tet_valid (E,T), owner (C,), fem_weights (C,4), particles
    (C,K), pbd_weights (E,C,K) and connection_valid (E,C). Resistance (K/W)
    broadcasts to (E,C); fixed masks and gross heat budgets (J) to each side.
    Missing owners, invalid cells and disabled links have zero anchors and heat.

    For signed interpolation B = [F,-P], g = dt/R and free inverse capacity D,
    cap g by dividing by max(1, B D B.T g) elementwise. This row-sum bound
    includes shared supports and stops an isolated pair at equilibrium. Then
    scale each link by the tightest participating node's remaining budget ratio.
    Anchors are pre-step; heat is positive FEM to PBD. Nodal heat is incoming,
    before the thermostat adds fixed_heat to cancel it on prescribed nodes.
    """
    dtype = fem_temperature.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 temperatures')
    if any(field.dtype != dtype for field in (pbd_temperature, fem_weights, pbd_weights)):
        raise TypeError('temperatures and weights must have the same dtype')
    if fem_temperature.ndim != 2 or pbd_temperature.ndim != 2 or len(fem_temperature) != len(pbd_temperature):
        raise ValueError('expected (E,N) temperatures')
    nenv, split = fem_temperature.shape
    dt = np.broadcast_to(np.asarray(timestep, dtype=dtype), (nenv,))
    if not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError('expected positive finite timestep')
    if (owner.ndim != 1 or tets.ndim != 2 or tets.shape[1] != 4 or particles.ndim != 2
            or len(particles) != len(owner) or not particles.shape[1]
            or any(field.dtype.kind not in 'iu' for field in (owner, tets, particles))):
        raise ValueError('invalid binding topology')
    shape = (nenv, len(owner))
    if (tet_valid.shape != (nenv, len(tets)) or connection_valid.shape != shape
            or fem_weights.shape != (len(owner), 4) or pbd_weights.shape != (nenv, *particles.shape)):
        raise ValueError('inconsistent masks or weights')
    if tet_valid.dtype != np.bool_ or connection_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    for indices, size in ((tets, split), (particles, pbd_temperature.shape[1])):
        if np.any(indices < 0) or np.any(indices >= size):
            raise IndexError('node index out of bounds')

    def join(fem, pbd, kind=dtype):
        return np.concatenate((np.broadcast_to(np.asarray(fem, kind), fem_temperature.shape),
                               np.broadcast_to(np.asarray(pbd, kind), pbd_temperature.shape)), axis=1)

    temperature = join(fem_temperature, pbd_temperature)
    capacity = join(fem_capacity, pbd_capacity)
    fixed = join(fem_fixed, pbd_fixed, bool)
    limit = join(fem_heat_limit, pbd_heat_limit)
    if not np.isfinite(temperature).all() or not np.isfinite(capacity).all() or np.any(capacity < 0):
        raise ValueError('expected finite temperatures and nonnegative finite capacities')
    if not np.all(limit >= 0):
        raise ValueError('expected nonnegative heat limits')

    bound = (owner >= 0) & (owner < len(tets))
    active = np.zeros(shape, bool)
    active[:, bound] = connection_valid[:, bound] & tet_valid[:, owner[bound]]
    env, row = np.nonzero(active)
    nodes = np.column_stack((tets[owner[row]].astype(np.intp), split + particles[row].astype(np.intp)))
    if np.any(np.diff(np.sort(nodes, axis=1), axis=1) == 0):
        raise ValueError('expected distinct nodes within each support')
    slots = (env[:, None], nodes)
    left, right = fem_weights[row], pbd_weights[env, row]
    for side in (left, right):
        if (not np.isfinite(side).all() or np.any((side < 0) | (side > 1))
                or np.any(abs(side.sum(axis=1) - 1) > side.shape[1] * np.finfo(dtype).eps)):
            raise ValueError('expected normalized barycentric weights')
    weights = np.column_stack((left, right))
    if np.any((weights > 0) & ~fixed[slots] & (capacity[slots] == 0)):
        raise ValueError('active free nodes need positive capacity')
    thermal_resistance = np.broadcast_to(np.asarray(resistance, dtype=dtype), shape)[active]
    if not np.isfinite(thermal_resistance).all() or np.any(thermal_resistance <= 0):
        raise ValueError('expected positive finite active resistance')

    def scatter(values):
        total = np.zeros_like(temperature)
        np.add.at(total, slots, values)
        return total

    fem_anchor = np.zeros(shape, dtype)
    pbd_anchor = np.zeros(shape, dtype)
    samples = temperature[slots] * weights
    fem_anchor[active] = samples[:, :4].sum(axis=1)
    pbd_anchor[active] = samples[:, 4:].sum(axis=1)
    conductance = dt[env] / thermal_resistance
    load = scatter(weights * conductance[:, None])
    free = ~fixed & (capacity > 0)
    response = np.divide(load, capacity, out=np.zeros_like(load), where=free)
    scale = np.maximum(1, (weights * response[slots]).sum(axis=1))
    requested = (fem_anchor[active] - pbd_anchor[active]) * (conductance / scale)
    demand = scatter(weights * abs(requested[:, None]))
    ratio = np.divide(limit, demand, out=np.ones_like(demand), where=demand > limit)
    heat = np.zeros(shape, dtype)
    heat[active] = requested * np.where(weights > 0, ratio[slots], 1).min(axis=1)
    transfer = weights * heat[active, None]
    transfer[:, :4] *= -1
    incoming = scatter(transfer)
    reaction = np.where(fixed, -incoming, 0)
    moving = free & (incoming != 0)
    temperature[moving] += incoming[moving] / capacity[moving]
    return FemPbdHeat(temperature[:, :split], temperature[:, split:], incoming[:, :split], incoming[:, split:],
                      reaction[:, :split], reaction[:, split:], fem_anchor, pbd_anchor, heat, active)
