"""Explicit axial dissipation and lumped heating on a cable graph."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableDissipationHeat(NamedTuple):
    extension_rate: np.ndarray
    elastic_power: np.ndarray
    dissipation_power: np.ndarray
    edge_heat: np.ndarray
    node_heat: np.ndarray
    temperature: np.ndarray
    reference_length: np.ndarray


def run(position, velocity, edges, rest_length, stiffness, damping, expansion,
        temperature, reference_temperature, heat_capacity, dt, fixed=False) -> CableDissipationHeat:
    """Heat one frame without moving nodes. States are (nenv, nnode, 3).

    Material fields broadcast to (nenv, nedge), temperatures, heat capacity
    and fixed to (nenv, nnode), and dt to (nenv, 1). Fixed nodes have zero
    velocity but retain their heat share. Coincident ends have zero rate.

    During the mechanical evaluation the thermal rest length is frozen.
    Elastic power is the signed storage rate of a bilateral spring. Only
    viscous power heats the endpoints, in equal shares. Pass temperature
    forward, keeping the original rest_length at reference_temperature.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching states of shape (nenv, nnode, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise ValueError('expected matching float32 or float64 states')
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    nenv, nnode = position.shape[:2]
    if np.any(edges < 0) or np.any(edges >= nnode):
        raise ValueError('node index out of range')
    fixed = np.broadcast_to(fixed, (nenv, nnode))
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    rest_length, stiffness, damping, expansion = (
        np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, len(edges)))
        for value in (rest_length, stiffness, damping, expansion)
    )
    temperature, reference_temperature, heat_capacity = (
        np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, nnode))
        for value in (temperature, reference_temperature, heat_capacity)
    )
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv, 1))
    if not all(np.isfinite(value).all() for value in (rest_length, stiffness, damping, expansion,
                                                     temperature, reference_temperature, heat_capacity, dt)):
        raise ValueError('expected finite materials, temperatures, capacities and timestep')
    if np.any(rest_length <= 0) or np.any(heat_capacity <= 0):
        raise ValueError('expected positive rest length and heat capacity')
    if np.any(stiffness < 0) or np.any(damping < 0) or np.any(dt < 0):
        raise ValueError('expected nonnegative stiffness, damping and timestep')

    start, end = edges.T

    def thermal_length(values):
        change = values - reference_temperature
        length = rest_length + rest_length * expansion * (0.5 * (change[:, start] + change[:, end]))
        if np.any(length <= 0) or not np.isfinite(length).all():
            raise ValueError('expected finite positive thermal reference length')
        return length

    length, tangent = _normalize(position[:, end] - position[:, start])
    velocity = np.where(fixed[..., None], 0, velocity)
    rate = np.sum((velocity[:, end] - velocity[:, start]) * tangent, axis=-1)
    elastic_power = stiffness * (length - thermal_length(temperature)) * rate
    dissipation_power = (damping * rate) * rate
    edge_heat = dissipation_power * dt
    node_heat = np.zeros_like(temperature)
    half_heat = 0.5 * edge_heat
    np.add.at(node_heat, (slice(None), start), half_heat)
    np.add.at(node_heat, (slice(None), end), half_heat)
    updated = temperature + node_heat / heat_capacity
    return CableDissipationHeat(rate, elastic_power, dissipation_power, edge_heat,
                                node_heat, updated, thermal_length(updated))
