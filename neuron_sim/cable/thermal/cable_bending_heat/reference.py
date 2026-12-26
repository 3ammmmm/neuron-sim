"""Viscous turning-angle hinges with lumped material heat capacity."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry import reference as cable_bending_geometry


class CableBendingHeat(NamedTuple):
    hinge_valid: np.ndarray
    angle_rate: np.ndarray
    moment: np.ndarray
    force_start: np.ndarray
    force_middle: np.ndarray
    force_end: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    power: np.ndarray
    hinge_heat: np.ndarray
    node_capacity: np.ndarray
    node_heat: np.ndarray
    temperature: np.ndarray
    mechanical_work: np.ndarray
    total_heat: np.ndarray


def run(position, velocity, edges, damping, heat_capacity, temperature, dt, fixed=False) -> CableBendingHeat:
    """Evaluate one frozen (nenv, nnode, 3) frame, advancing only temperature.

    Damping (J s/rad²), temperature and fixed broadcast over nodes, dt over
    (nenv, 1). heat_capacity is total J/K per edge, independent of stretch;
    each half belongs to its endpoint. A hinge heats its two adjacent edges
    in proportion to their capacities. Fixed nodes have zero velocity but
    retain thermal mass and receive heat.

    Hinge fields including the three forces use the middle node's slot.
    Undefined bending axes give zero response. Power is positive dissipation
    in W; mechanical_work and total_heat are signed per-environment J.
    """
    edges = np.asarray(edges)
    geometry = cable_bending_geometry.run(position, edges)
    dtype = position.dtype
    if velocity.shape != position.shape or velocity.dtype != dtype:
        raise ValueError('expected matching position and velocity shapes and dtypes')
    shape = position.shape[:2]
    fixed = np.broadcast_to(fixed, shape)
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    damping = np.broadcast_to(np.asarray(damping, dtype=dtype), shape)
    temperature = np.broadcast_to(np.asarray(temperature, dtype=dtype), shape)
    capacity = np.broadcast_to(np.asarray(heat_capacity, dtype=dtype), geometry.edge_length.shape)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (shape[0], 1))
    if not all(np.isfinite(value).all() for value in (damping, temperature, capacity, dt)):
        raise ValueError('expected finite material data, temperature and timestep')
    if np.any(capacity <= 0) or np.any(damping < 0) or np.any(dt < 0):
        raise ValueError('expected positive heat capacity and nonnegative damping and dt')

    start, end = edges.T
    velocity = np.where(fixed[..., None], 0, velocity)
    relative = velocity[:, end] - velocity[:, start]
    length = geometry.edge_length[..., None]

    def gradient(middle):
        transverse = np.cross(geometry.direction[:, middle], geometry.tangent)
        return np.divide(transverse, length, out=np.zeros_like(transverse), where=length > 0)

    before, after = gradient(end), gradient(start)
    rate = np.zeros(shape, dtype=dtype)
    rate[:, end] = -np.sum(before * relative, axis=-1)
    rate[:, start] += np.sum(after * relative, axis=-1)
    moment = -damping * rate
    force_start = np.zeros_like(position)
    force_end = np.zeros_like(position)
    force_start[:, end] = moment[:, end, None] * before
    force_end[:, start] = moment[:, start, None] * after
    force_middle = -(force_start + force_end)
    node_force = force_middle.copy()
    node_force[:, start] += force_start[:, end]
    node_force[:, end] += force_end[:, start]
    reaction = np.where(fixed[..., None], -node_force, 0)
    work = np.sum(node_force * velocity, axis=(1, 2)) * dt[:, 0]

    power = -moment * rate
    hinge_heat = power * dt
    half = 0.5 * capacity
    node_capacity = np.zeros(shape, dtype=dtype)
    node_capacity[:, start] = half
    node_capacity[:, end] += half
    node_heat = 0.5 * hinge_heat
    node_heat[:, start] += 0.5 * hinge_heat[:, end] * (half / node_capacity[:, end])
    node_heat[:, end] += 0.5 * hinge_heat[:, start] * (half / node_capacity[:, start])
    rise = np.divide(node_heat, node_capacity, out=np.zeros_like(node_heat), where=node_capacity > 0)
    return CableBendingHeat(geometry.direction_valid, rate, moment, force_start, force_middle, force_end,
                            node_force, reaction, power, hinge_heat, node_capacity, node_heat,
                            temperature + rise, work, node_heat.sum(axis=1))
