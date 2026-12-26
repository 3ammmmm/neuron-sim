"""Unilateral cable loads through prescribed frictionless point guides."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableGuide(NamedTuple):
    side_length: np.ndarray
    side_rate: np.ndarray
    tangent: np.ndarray
    length: np.ndarray
    length_rate: np.ndarray
    extension: np.ndarray
    tension: np.ndarray
    node_force: np.ndarray
    guide_force: np.ndarray
    support_reaction: np.ndarray


def run(position, velocity, edges, guide_position, guide_velocity, support_id, nsupport,
        target_length, stiffness, damping=0, target_rate=0) -> CableGuide:
    """Evaluate one frame, with one guide per static endpoint pair (G, 2).

    Node and guide states have shapes (E, N, 3) and (E, G, 3). Parameters
    broadcast to (E, G); positive target_rate pays out. The signed extension
    is path length minus current target. At or beyond the limit, a single
    spring-damper acts on this extension and its rate, never in compression.

    Side axes follow edges, tangents point from nodes to guide. A collapsed
    side has zero tangent, rate and load. guide_force is the cable load on
    each guide; support_reaction sums these by static support_id (G,), i.e.
    the reaction on the supports, opposite to the resultant on the nodes.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (nenv, nnode, 3) states')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(
        state.dtype != dtype for state in (velocity, guide_position, guide_velocity)
    ):
        raise ValueError('expected matching float32 or float64 states')
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer (nguide, 2) edges')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise ValueError('node index out of range')
    shape = (len(position), len(edges))
    if guide_position.shape != (*shape, 3) or guide_velocity.shape != guide_position.shape:
        raise ValueError('expected matching (nenv, nguide, 3) guide states')
    if not isinstance(nsupport, (int, np.integer)) or isinstance(nsupport, bool) or nsupport < 0:
        raise ValueError('expected nonnegative integer nsupport')
    support_id = np.asarray(support_id)
    if support_id.shape != (len(edges),) or support_id.dtype.kind not in 'iu':
        raise ValueError('expected integer (nguide,) support IDs')
    if np.any(support_id < 0) or np.any(support_id >= nsupport):
        raise ValueError('support index out of range')
    target_length, stiffness, damping, target_rate = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        for value in (target_length, stiffness, damping, target_rate)
    )
    for value in (target_length, stiffness, damping):
        if not np.all(np.isfinite(value) & (value >= 0)):
            raise ValueError('expected finite nonnegative length, stiffness and damping')
    if not np.all(np.isfinite(target_rate)):
        raise ValueError('expected finite target rate')

    side_length, tangent = _normalize(guide_position[:, :, None] - position[:, edges])
    relative_velocity = guide_velocity[:, :, None] - velocity[:, edges]
    side_rate = np.sum(tangent * relative_velocity, axis=-1)
    length = side_length.sum(axis=-1)
    length_rate = side_rate.sum(axis=-1)
    extension = length - target_length
    trial = stiffness * extension + damping * (length_rate - target_rate)
    tension = np.where((extension >= 0) & (length > 0), np.maximum(trial, 0), 0)
    side_force = tension[..., None, None] * tangent
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), edges), side_force)
    guide_force = -side_force.sum(axis=2)
    support_reaction = np.zeros((len(position), nsupport, 3), dtype=dtype)
    np.add.at(support_reaction, (slice(None), support_id), guide_force)
    return CableGuide(side_length, side_rate, tangent, length, length_rate, extension, tension,
                      node_force, guide_force, support_reaction)
