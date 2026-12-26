"""Implicit heat exchange through shared rigid/cloth/cable junctions."""

from typing import NamedTuple

import numpy as np


class ThermalSide(NamedTuple):
    temperature: np.ndarray
    heat: np.ndarray
    fixed_heat: np.ndarray


class RigidClothCableHeat(NamedTuple):
    rigid: ThermalSide
    cloth: ThermalSide
    cable: ThermalSide
    junction_temperature: np.ndarray
    junction_heat: np.ndarray
    branch_heat: np.ndarray


def rigid_cloth_cable_heat(
    rigid_temperature, cloth_temperature, cable_temperature, junction_temperature,
    bindings, weights, coordinate, conductance, rigid_capacity, cloth_capacity, cable_capacity,
    junction_capacity, dt, *, active=True, rigid_fixed=False, cloth_fixed=False, cable_fixed=False,
) -> RigidClothCableHeat:
    """Advance (env, node) states and (env, junction) history by backward Euler.

    Each binding lists one body, three triangle vertices and two segment ends.
    Weights broadcast to (env, junction, 3), coordinate to (env, junction),
    conductance and active to (env, junction, 3) in rigid, cloth, cable order.
    Capacities and fixed masks broadcast to their states; dt is scalar or (env, 1).
    Zero-capacity junctions equilibrate instantly; isolated ones keep history.

    Branch heat is dt times conductance times final junction minus final
    interpolated temperature. Side heat sums incoming energy before thermostat
    compensation (fixed_heat). Junction heat is net energy into storage.

    With interpolation W, inverse capacity R (zero at thermostats), and
    D = dt * conductance, each side contributes the block equation
    (I + D W R W.T) q - D delta_j = D (T_j - W T). The last rows enforce
    sum_sides(q) + C_j delta_j = 0 for each junction.
    """
    dtype = rigid_temperature.dtype
    nenv, count = junction_temperature.shape
    states = rigid_temperature, cloth_temperature, cable_temperature
    for state in (*states, junction_temperature):
        if state.ndim != 2 or len(state) != nenv or not np.isfinite(state).all():
            raise ValueError('expected finite (env, node) temperatures')
        if dtype not in (np.float32, np.float64) or state.dtype != dtype:
            raise TypeError('temperatures must share a float32 or float64 dtype')
    bindings = np.asarray(bindings)
    if bindings.shape != (count, 6) or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (junction, 6) bindings')

    def mask(value, shape):
        result = np.broadcast_to(value, shape)
        if result.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        return result

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    def nonnegative(value, shape):
        result = field(value, shape)
        if not np.all(np.isfinite(result) & (result >= 0)):
            raise ValueError('expected finite nonnegative capacity, conductance or timestep')
        return result

    shape = junction_temperature.shape
    branch_shape = (*shape, 3)
    enabled = mask(active, branch_shape)
    strength = nonnegative(np.where(enabled, conductance, 0), branch_shape)
    step = nonnegative(dt, (nenv, 1))
    transfer = strength * step[..., None]
    storage = nonnegative(junction_capacity, shape)
    isolated = ~np.any(transfer, axis=-1)
    size = 3 * count
    identity = np.eye(count, dtype=dtype)
    incidence = np.repeat(identity, 3, axis=0)
    system = np.zeros((nenv, size + count, size + count), dtype=dtype)
    rhs = np.zeros((nenv, size + count, 1), dtype=dtype)
    system[:, :size, size:] = -transfer.reshape(nenv, size, 1) * incidence
    system[:, size:, :size] = incidence.T
    system[:, size:, size:] = identity * np.where(isolated, 1, storage)[..., None]

    def assemble(side, state, capacity, fixed, indices):
        fixed = mask(fixed, state.shape)
        capacity = nonnegative(capacity, state.shape)
        if np.any((capacity == 0) & ~fixed):
            raise ValueError('free nodes require positive capacity')
        inverse = np.divide(1, capacity, out=np.zeros_like(state), where=~fixed)
        env, joint = np.nonzero(strength[..., side] > 0)
        nodes = indices[joint]
        if np.any(nodes < 0) or np.any(nodes >= state.shape[1]):
            raise IndexError('connected node out of range')
        if side == 1:
            basis = field(weights, branch_shape)[env, joint]
            if not np.all(abs(basis.sum(axis=1) - 1) <= 3 * np.finfo(dtype).eps):
                raise ValueError('cloth weights must sum to one')
        elif side == 2:
            fraction = field(coordinate, shape)[env, joint]
            basis = np.stack((1 - fraction, fraction), axis=1)
        else:
            basis = np.ones(nodes.shape, dtype=dtype)
        if not np.all((basis >= 0) & (basis <= 1)):
            raise ValueError('interpolation weights must be in [0, 1]')
        interpolation = np.zeros((*shape, state.shape[1]), dtype=dtype)
        np.add.at(interpolation, (env[:, None], joint[:, None], nodes), basis)
        rows = slice(side, size, 3)
        coupling = (interpolation * inverse[:, None, :]) @ interpolation.swapaxes(1, 2)
        system[:, rows, rows] = identity + transfer[..., side, None] * coupling
        gap = junction_temperature - (interpolation @ state[..., None])[..., 0]
        rhs[:, rows, 0] = transfer[..., side] * gap
        return interpolation, inverse, fixed

    sides = (
        assemble(0, rigid_temperature, rigid_capacity, rigid_fixed, bindings[:, :1]),
        assemble(1, cloth_temperature, cloth_capacity, cloth_fixed, bindings[:, 1:4]),
        assemble(2, cable_temperature, cable_capacity, cable_fixed, bindings[:, 4:]),
    )
    solution = np.linalg.solve(system, rhs)[..., 0]
    branch = solution[:, :size].reshape(branch_shape)
    updated = junction_temperature.copy()
    np.add(updated, solution[:, size:], out=updated, where=~isolated)
    results = []
    for side, (state, (interpolation, inverse, fixed)) in enumerate(zip(states, sides, strict=True)):
        heat = (interpolation.swapaxes(1, 2) @ branch[..., side, None])[..., 0]
        temperature = state.copy()
        np.add(state, inverse * heat, out=temperature, where=~fixed & (heat != 0))
        results.append(ThermalSide(temperature, heat, np.where(fixed, -heat, 0)))
    return RigidClothCableHeat(*results, updated, -branch.sum(axis=-1), branch)
