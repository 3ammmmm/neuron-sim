"""Thermal rest lengths and axial cable loads at a prescribed configuration."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core import cable_nodal_force
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableThermalStrain(NamedTuple):
    thermal_extension: np.ndarray
    reference_length: np.ndarray
    reference_rate: np.ndarray
    extension: np.ndarray
    extension_rate: np.ndarray
    tension: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray


def run(position, velocity, edges, rest_length, stiffness, damping, expansion,
        temperature, previous_temperature, reference_temperature, dt,
        fixed=False, tension_only=True) -> CableThermalStrain:
    """Evaluate one frame without integration. States have shape (nenv, nnode, 3).

    Temperatures and fixed broadcast to (nenv, nnode); material fields and
    tension_only to (nenv, nedge). dt is scalar or broadcastable to (nenv, 1).
    Linear temperature profiles use the mean endpoint temperature change.
    rest_length is always the original length at reference_temperature.

    Fixed nodes have zero speed and retain the load balanced by reaction.
    Unilateral segments carry no load below their thermal reference length
    and cannot push. Bilateral segments return signed spring-damper tension.
    Coincident ends retain length data but have no axial rate or force.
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
    edge_shape = (nenv, len(edges))
    fixed = np.broadcast_to(fixed, (nenv, nnode))
    tension_only = np.broadcast_to(tension_only, edge_shape)
    if fixed.dtype != np.bool_ or tension_only.dtype != np.bool_:
        raise ValueError('expected boolean masks')
    rest_length, stiffness, damping, expansion = (
        np.broadcast_to(np.asarray(value, dtype=dtype), edge_shape)
        for value in (rest_length, stiffness, damping, expansion)
    )
    temperature, previous_temperature, reference_temperature = (
        np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, nnode))
        for value in (temperature, previous_temperature, reference_temperature)
    )
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv, 1))
    if not all(np.isfinite(value).all() for value in (rest_length, stiffness, damping, expansion,
                                                     temperature, previous_temperature, reference_temperature, dt)):
        raise ValueError('expected finite material parameters, temperatures and timestep')
    if np.any(dt <= 0) or np.any(rest_length <= 0) or np.any(stiffness < 0) or np.any(damping < 0):
        raise ValueError('expected positive dt and rest length, nonnegative stiffness and damping')

    start, end = edges.T

    def thermal_change(baseline):
        change = temperature - baseline
        return rest_length * expansion * (0.5 * (change[:, start] + change[:, end]))

    thermal_extension = thermal_change(reference_temperature)
    reference_length = rest_length + thermal_extension
    reference_rate = thermal_change(previous_temperature) / dt
    if np.any(reference_length <= 0):
        raise ValueError('thermal reference length must be positive')

    length, tangent = _normalize(position[:, end] - position[:, start])
    valid = length > 0
    velocity = np.where(fixed[..., None], 0, velocity)
    rate = np.sum((velocity[:, end] - velocity[:, start]) * tangent, axis=-1)
    extension = length - reference_length
    extension_rate = np.where(valid, rate - reference_rate, 0)
    signed = stiffness * extension + damping * extension_rate
    active = valid & (~tension_only | ((extension >= 0) & (signed > 0)))
    tension = np.where(active, signed, 0)
    force = tension[..., None] * tangent
    node_force = cable_nodal_force.run(edges, force, -force, active, nnode).node_force
    reaction = np.where(fixed[..., None], -node_force, 0)
    return CableThermalStrain(thermal_extension, reference_length, reference_rate, extension,
                              extension_rate, tension, node_force, reaction)
