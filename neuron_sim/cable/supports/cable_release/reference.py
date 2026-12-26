"""Sustained overload and release of independent cable endpoint bindings."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_axial_step import reference as cable_axial_step
from neuron_sim.cable.core import cable_nodal_force
from neuron_sim.cable.core.cable_node_step import reference as cable_node_step


class CableRelease(NamedTuple):
    connected: np.ndarray
    overload_time: np.ndarray
    released: np.ndarray
    tension: np.ndarray
    binding_force: np.ndarray
    reaction: np.ndarray
    node_force: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def run(position, velocity, inv_mass, edges, rest_length, stiffness, damping, external_force, dt,
        binding_force, connected, overload_time, threshold, duration, reconnect=False,
        edge_valid=True, node_valid=True, fixed=False) -> CableRelease:
    """Advance (E,N,3) nodes with (C,2) edges and (E,C,2) endpoint history.

    Endpoint fields broadcast in start/end order; binding_force adds a final
    xyz axis and is the prescribed support load on the cable. reaction is its
    opposite on the support. Permanent node constraints are independent.
    dt is scalar or (E,1). Other node and edge inputs follow cable_axial_step.

    Only positive net axial tension counts. Strict overload accumulates time
    until duration is reached; recovery and release clear the timer. released
    is a one-frame event. Explicit reconnection wins for that frame. Disabled
    slots freeze history and transmit no load. Feed connected and overload_time
    back next frame, never the masked output in place of a new prescribed load.
    """
    edges = np.asarray(edges)
    axial = cable_axial_step.run(position, velocity, inv_mass, edges, rest_length, stiffness, damping,
                                 external_force, 0, edge_valid, node_valid, fixed)
    dtype = position.dtype
    shape = (*axial.tension.shape, 2)
    connected = np.broadcast_to(connected, shape)
    reconnect = np.broadcast_to(reconnect, shape)
    if connected.dtype != np.bool_ or reconnect.dtype != np.bool_:
        raise ValueError('expected boolean connection masks')
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(position), 1))
    history, threshold, duration = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape) for value in (overload_time, threshold, duration)
    )
    for field in (dt, history, threshold, duration):
        if not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError('expected finite nonnegative times and thresholds')

    nodes = np.broadcast_to(node_valid, position.shape[:2])
    start, end = edges.T
    valid = edge_valid & nodes[:, start] & nodes[:, end]
    enabled = valid[..., None]
    tension = np.maximum(axial.tension, 0)
    overloaded = enabled & connected & ~reconnect & (tension[..., None] > threshold)
    elapsed = np.where(overloaded, history + dt[..., None], 0)
    released = overloaded & (elapsed >= duration)
    attached = (connected | (enabled & reconnect)) & ~released
    elapsed = np.where(enabled, np.where(released, 0, elapsed), history)

    prescribed = np.broadcast_to(np.asarray(binding_force, dtype=dtype), (*shape, 3))
    applied = np.where((enabled & attached)[..., None], prescribed, 0)
    loads = cable_nodal_force.run(edges, applied[:, :, 0], applied[:, :, 1], valid, position.shape[1])
    force = axial.node_force + loads.node_force
    constrained = np.asarray(fixed) | (np.asarray(inv_mass, dtype=dtype) == 0)
    state = cable_node_step.run(position, velocity, force, inv_mass, 0, dt, nodes, constrained)
    return CableRelease(attached, elapsed, released, tension, applied, -applied, force, state.position, state.velocity)
