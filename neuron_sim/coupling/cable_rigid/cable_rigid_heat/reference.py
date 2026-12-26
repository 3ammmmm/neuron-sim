"""Conservative thermal contacts between cable ends and rigid bodies."""

from typing import NamedTuple

import numpy as np


class CableRigidHeat(NamedTuple):
    node_temperature: np.ndarray
    body_temperature: np.ndarray
    heat_rate: np.ndarray
    node_heat: np.ndarray
    body_heat: np.ndarray
    external_heat: np.ndarray


def run(node_temperature, body_temperature, node_capacity, body_capacity, joints,
        contact_length, resistance, dt, *, active=True, node_fixed=False, body_fixed=False,
        edges=None) -> CableRigidHeat:
    """Advance (env, node) and (env, body) temperatures without modifying inputs.

    joints is (slot, 2) or (env, slot, 2) of local (end node, body) ids.
    Supply static cable edges to validate ends, otherwise joints declare them.
    Inactive slots may contain padding. Contact fields broadcast to (env, slot),
    capacities (J/K) and fixed masks to their temperatures, dt (s) to (env,).

    G = length / resistance (W/K). Each free end shares its capacity among
    incident conductances in proportion to G. Integrate these pairs exactly
    from the same initial temperatures, then pool their energies. This gives
    a bounded explicit network step, exact for an isolated or parallel pair.
    heat_rate is step-average W into the cable (zero for zero dt). Both heat
    arrays are inward J before thermostat reactions. external_heat (env,) is
    net J supplied by thermostats, equal to the free ends' energy change.
    """
    if (node_temperature.ndim != 2 or body_temperature.ndim != 2
            or len(node_temperature) != len(body_temperature)):
        raise ValueError('expected matching environment axes on temperature matrices')
    dtype = node_temperature.dtype
    if dtype not in (np.float32, np.float64) or body_temperature.dtype != dtype:
        raise TypeError('expected matching float32 or float64 temperatures')
    nenv, nnode = node_temperature.shape
    joints = np.asarray(joints)
    if joints.ndim not in (2, 3) or joints.shape[-1] != 2 or joints.dtype.kind not in 'iu':
        raise ValueError('expected integer (node, body) pairs')
    shape = (nenv, joints.shape[-2])
    joints = np.broadcast_to(joints, (*shape, 2))

    def mask(value, target):
        result = np.broadcast_to(value, target)
        if result.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        return result

    def field(value, target):
        return np.broadcast_to(np.asarray(value, dtype=dtype), target)

    env, slot = np.nonzero(mask(active, shape))
    node, body = joints[env, slot].T
    if (np.any(node < 0) or np.any(node >= nnode) or np.any(body < 0)
            or np.any(body >= body_temperature.shape[1])):
        raise ValueError('invalid active joint index')
    if edges is not None:
        edges = np.asarray(edges)
        if (edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu'
                or np.any(edges < 0) or np.any(edges >= nnode)):
            raise ValueError('invalid cable edges')
        if np.any(np.bincount(edges.astype(np.intp).ravel(), minlength=nnode)[node] != 1):
            raise ValueError('only cable ends can be joined')
    length = field(contact_length, shape)[env, slot]
    resistance = field(resistance, shape)[env, slot]
    dt = field(dt, (nenv,))
    if (not all(np.isfinite(value).all() for value in (length, resistance, dt))
            or np.any(length < 0) or np.any(resistance <= 0) or np.any(dt < 0)):
        raise ValueError('expected finite nonnegative length and dt, positive finite resistance')
    conductance = length / resistance
    step = dt[env]
    left, right = (env, node), (env, body)

    def endpoint(temperature, capacity, fixed, index):
        capacity = field(capacity, temperature.shape)
        fixed = mask(fixed, temperature.shape)
        if (not np.isfinite(temperature).all() or not np.isfinite(capacity).all()
                or np.any(capacity < 0) or np.any((capacity == 0) & ~fixed)):
            raise ValueError('expected finite temperatures and positive free capacities')
        inverse = np.divide(1, capacity, out=np.zeros_like(temperature), where=~fixed)
        total = np.zeros_like(temperature)
        np.add.at(total, index, conductance)
        return inverse, fixed, total[index] * inverse[index]

    node_inv, node_fixed, node_decay = endpoint(node_temperature, node_capacity, node_fixed, left)
    body_inv, body_fixed, body_decay = endpoint(body_temperature, body_capacity, body_fixed, right)
    decay = step * (node_decay + body_decay)
    factor = np.divide(-np.expm1(-decay), decay, out=np.ones_like(decay), where=decay != 0)
    rate = conductance * (body_temperature[right] - node_temperature[left]) * factor
    heat_rate = np.zeros(shape, dtype=dtype)
    heat_rate[env, slot] = np.where(step > 0, rate, 0)
    energy = step * rate

    def advance(temperature, inverse, fixed, index, heat):
        total = np.zeros_like(temperature)
        np.add.at(total, index, heat)
        updated = temperature.copy()
        np.add(temperature, total * inverse, out=updated, where=~fixed & (total != 0))
        return updated, total, -np.sum(total, axis=1, where=fixed)

    nodes, node_heat, node_supply = advance(node_temperature, node_inv, node_fixed, left, energy)
    bodies, body_heat, body_supply = advance(body_temperature, body_inv, body_fixed, right, -energy)
    return CableRigidHeat(nodes, bodies, heat_rate, node_heat, body_heat, node_supply + body_supply)
