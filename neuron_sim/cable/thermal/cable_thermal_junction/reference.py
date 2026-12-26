"""Backward Euler heat exchange between cable endpoints and lumped junctions."""

from typing import NamedTuple

import numpy as np


class CableThermalJunction(NamedTuple):
    temperature: np.ndarray
    junction_temperature: np.ndarray
    branch_heat: np.ndarray
    node_heat: np.ndarray
    junction_heat: np.ndarray
    external_heat: np.ndarray


def run(temperature, junction_temperature, branches, node_capacity, junction_capacity,
        resistance, dt, connected=True, fixed=False) -> CableThermalJunction:
    """Advance (nenv, nnode) and (nenv, njunction) temperatures one step.

    Integer (node, junction) pairs have shape (nbranch, 2), optionally batched.
    Capacities and fixed node masks broadcast to their state shapes; resistance
    and connected broadcast to (nenv, nbranch), dt to (nenv, 1). Positive
    infinite resistance insulates. Feed both temperatures back as the only
    history; replace selected entries before a step to reset them locally.

    Branch heat is dt times the final node-to-junction temperature drop over
    resistance. External heat is its fixed-node part, positive into the system.
    Node and junction heat are signed changes in stored energy, not rates.
    """
    if (temperature.ndim != 2 or junction_temperature.ndim != 2
            or len(temperature) != len(junction_temperature)):
        raise ValueError('expected batched node and junction temperatures')
    dtype = temperature.dtype
    if dtype not in (np.float32, np.float64) or junction_temperature.dtype != dtype:
        raise ValueError('expected matching float32 or float64 states')
    if not np.isfinite(temperature).all() or not np.isfinite(junction_temperature).all():
        raise ValueError('expected finite temperatures')
    nenv, nnode = temperature.shape
    branches = np.asarray(branches)
    if branches.ndim not in (2, 3) or branches.shape[-1] != 2 or branches.dtype.kind not in 'iu':
        raise ValueError('expected integer (node, junction) pairs')
    shape = (nenv, branches.shape[-2])
    pairs = np.broadcast_to(branches, (*shape, 2))
    node, junction = pairs[..., 0], pairs[..., 1]
    if np.any(pairs < 0) or np.any(node >= nnode) or np.any(junction >= junction_temperature.shape[1]):
        raise ValueError('branch index out of range')
    connected = np.broadcast_to(connected, shape)
    fixed = np.broadcast_to(fixed, temperature.shape)
    if connected.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise ValueError('expected boolean masks')

    def positive(value, target, allow_inf=False):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), target)
        if not np.all(array > 0) or (not allow_inf and not np.isfinite(array).all()):
            raise ValueError('expected positive capacities, resistance and dt; only resistance may be infinite')
        return array

    node_capacity = positive(node_capacity, temperature.shape)
    junction_capacity = positive(junction_capacity, junction_temperature.shape)
    resistance = positive(resistance, shape, allow_inf=True)
    dt = positive(dt, (nenv, 1))
    active = connected & np.isfinite(resistance)
    env = np.arange(nenv)[:, None]
    anchored = fixed[env, node]
    drop = temperature[env, node] - junction_temperature[env, junction]

    def coupling(index, inverse_capacity):
        shared = index[:, :, None] == index[:, None, :]
        return shared * inverse_capacity[:, :, None]

    matrix = coupling(node, np.where(anchored, 0, 1 / node_capacity[env, node]))
    matrix += coupling(junction, 1 / junction_capacity[env, junction])
    matrix *= active[:, :, None] & active[:, None, :]
    diagonal = np.arange(shape[1])
    matrix[:, diagonal, diagonal] += np.where(active, resistance / dt, 1)
    heat = np.linalg.solve(matrix, np.where(active, drop, 0)[..., None])[..., 0]

    node_heat = np.zeros_like(temperature)
    junction_heat = np.zeros_like(junction_temperature)
    np.add.at(node_heat, (env, node), np.where(anchored, 0, -heat))
    np.add.at(junction_heat, (env, junction), heat)
    updated = np.where(node_heat == 0, temperature, temperature + node_heat / node_capacity)
    updated_junction = np.where(junction_heat == 0, junction_temperature,
                                junction_temperature + junction_heat / junction_capacity)
    return CableThermalJunction(updated, updated_junction, heat, node_heat, junction_heat,
                                np.where(anchored, heat, 0))
