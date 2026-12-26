"""Forced convection on the current lateral surface of straight cable elements."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableConvection(NamedTuple):
    valid: np.ndarray
    area: np.ndarray
    axial_speed: np.ndarray
    transverse_speed: np.ndarray
    endpoint_power: np.ndarray
    node_heat: np.ndarray
    external_heat: np.ndarray
    boundary_heat: np.ndarray
    temperature: np.ndarray


def run(position, velocity, edges, flow, radius, temperature, ambient_temperature,
        heat_capacity, axial_transfer, transverse_transfer, dt, fixed=False) -> CableConvection:
    """Advance nodal temperature one explicit step without changing the inputs.

    Position, velocity and broadcastable fluid flow use (env, node, 3).
    Temperature, ambient temperature, capacity (J/K) and fixed use (env, node).
    Edges are static (edge, 2); radius and transfer slopes use (env, edge).
    Zero length or radius disables the element. At each end h (W/m²/K) is
    axial_transfer * |relative axial speed| + transverse_transfer * cross speed.
    Interpolate h and ambient-minus-cable temperature linearly along the edge.
    In the endpoint integral, cubic shape products weigh 1/4 for three equal
    indices and 1/12 otherwise.

    Endpoint speeds and inward power (W) follow edge order (env, edge, 2).
    Node heat includes all incident energy over scalar dt (s). External heat
    is the opposite energy per edge, boundary heat the share received by each
    fixed or zero-capacity reservoir (all in J). Both retain their temperature.
    """
    dtype = position.dtype
    if position.ndim != 3 or position.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 positions (env, node, 3)')
    if velocity.shape != position.shape or temperature.shape != position.shape[:2]:
        raise ValueError('inconsistent nodal shapes')
    if velocity.dtype != dtype or temperature.dtype != dtype:
        raise TypeError('position, velocity and temperature must have matching precision')
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges (edge, 2)')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise IndexError('node index out of range')

    def field(value, shape, nonnegative=False):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(array)) or (nonnegative and np.any(array < 0)):
            raise ValueError('nonfinite input or negative physical parameter')
        return array

    for state in (position, velocity, temperature):
        field(state, state.shape)
    relative = velocity - field(flow, position.shape)
    difference = field(ambient_temperature, temperature.shape) - temperature
    capacity = field(heat_capacity, temperature.shape, True)
    held = np.broadcast_to(np.asarray(fixed, dtype=bool), temperature.shape) | (capacity == 0)
    dt = field(dt, (), True)

    start, end = edges.T
    length, tangent = _normalize(position[:, end] - position[:, start])
    radius = field(radius, length.shape, True)
    valid = (length > 0) & (radius > 0)
    area = (2 * np.pi) * radius * length
    motion = np.where(valid[..., None, None], relative[:, edges], 0)
    direction = tangent[:, :, None, :]
    axial = np.abs(np.sum(motion * direction, axis=-1))
    transverse = np.linalg.norm(np.cross(direction, motion), axis=-1)
    transfer = (field(axial_transfer, length.shape, True)[..., None] * axial
                + field(transverse_transfer, length.shape, True)[..., None] * transverse)

    delta = difference[:, edges]
    common = transfer.sum(axis=-1, keepdims=True) * delta.sum(axis=-1, keepdims=True)
    power = area[..., None] * (common + 2 * transfer * delta) / 12
    node_heat = np.zeros_like(temperature)
    np.add.at(node_heat, (slice(None), edges), dt * power)
    external_heat = -dt * power.sum(axis=-1)
    boundary_heat = np.where(held, node_heat, 0)
    updated = temperature.copy()
    active = ~held & (node_heat != 0)
    updated[active] += node_heat[active] / capacity[active]
    return CableConvection(valid, area, axial, transverse, power, node_heat, external_heat, boundary_heat, updated)
