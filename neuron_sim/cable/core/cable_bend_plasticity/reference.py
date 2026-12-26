"""Rate-independent bending plasticity for directed cable chains."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry import reference as geometry
from neuron_sim.cable.core.cable_twist.reference import _frame


class CableBendPlasticity(NamedTuple):
    hinge_valid: np.ndarray
    yielded: np.ndarray
    curvature: np.ndarray
    trial_moment: np.ndarray
    moment: np.ndarray
    plastic_curvature: np.ndarray
    history: np.ndarray
    force_start: np.ndarray
    force_middle: np.ndarray
    force_end: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray


def run(position, edges, material, stiffness, yield_curvature, hardening=0,
        plastic_curvature=0, history=0, fixed=False) -> CableBendPlasticity:
    """Return one radial update and the restoring loads at the given geometry.

    Static directed edges index (nenv, nnode, 3) positions in metres. Material
    references broadcast to (nenv, nedge, 3). Hinge fields use middle-node
    slots. Integrated curvature is 2 tan(angle/2) about the bend axis, resolved
    on the averaged material director and binormal. Permanent curvature and
    moments have two components in that order. Other inputs broadcast to
    (nenv, nnode). The yield moment is stiffness * yield_curvature + hardening
    * accumulated plastic arc length (history); both moduli are in Nm.

    Pass returned plastic_curvature and history into the next call. Missing
    frames and unresolved reversals preserve state without loading. Endpoint
    forces differentiate elastic energy at fixed updated state with directors
    parallel transported (no spin). Fixed nodes retain their assembled load
    and report its negative as reaction, in N.
    """
    bend = geometry.run(position, edges)
    nodes = position.shape[:2]

    def field(value, shape=nodes):
        return np.broadcast_to(np.asarray(value, dtype=position.dtype), shape)

    stiffness, yield_curvature, hardening, history = map(field, (stiffness, yield_curvature, hardening, history))
    for parameter in (stiffness, yield_curvature, hardening, history):
        if not np.all(np.isfinite(parameter) & (parameter >= 0)):
            raise ValueError('expected finite nonnegative moduli, yield curvature and history')
    permanent = field(plastic_curvature, nodes + (2,))
    if not np.isfinite(permanent).all():
        raise ValueError('expected finite plastic curvature')
    fixed = np.broadcast_to(fixed, nodes)
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')

    tangent = bend.tangent
    director, binormal, frame_valid = _frame(tangent, field(material, tangent.shape))
    start, end = edges.T
    incoming = np.full(nodes[1], -1, dtype=np.intp)
    outgoing = np.full_like(incoming, -1)
    incoming[end] = outgoing[start] = np.arange(len(edges))
    middle = np.flatnonzero((incoming >= 0) & (outgoing >= 0))
    left, right = incoming[middle], outgoing[middle]
    before, after = tangent[:, left], tangent[:, right]
    valid = np.zeros(nodes, dtype=bool)
    valid[:, middle] = (frame_valid[:, left] & frame_valid[:, right]
                        & (bend.direction_valid[:, middle] | (bend.angle[:, middle] == 0)))
    summed = before + after
    denominator = np.where(valid[:, middle, None], 0.5 * np.sum(summed**2, axis=-1, keepdims=True), 1)
    axis = 2 * np.cross(before, after) / denominator
    basis = np.stack((director[:, left] + director[:, right], binormal[:, left] + binormal[:, right]), axis=-2) / 2
    curvature = np.zeros_like(permanent)
    components = np.sum(basis * axis[..., None, :], axis=-1)
    curvature[:, middle] = np.where(valid[:, middle, None], components, 0)

    trial = np.where(valid[..., None], stiffness[..., None] * (curvature - permanent), 0)
    magnitude, normal = geometry._normalize(trial)
    excess = magnitude - (stiffness * yield_curvature + hardening * history)
    yielded = excess > 0
    increment = np.divide(excess, stiffness + hardening, out=np.zeros_like(history), where=yielded)
    updated = np.where(yielded[..., None], permanent + increment[..., None] * normal, permanent)
    next_history = np.where(yielded, history + increment, history)
    limit = stiffness * yield_curvature + hardening * next_history
    moment = np.where(yielded[..., None], limit[..., None] * normal, trial)

    couple = np.sum(moment[:, middle, :, None] * basis, axis=-2)
    radial = np.sum(moment[:, middle] * curvature[:, middle], axis=-1, keepdims=True)

    def endpoint(other, edge, sign):
        gradient = (2 * np.cross(other, couple) - sign * radial * summed) / denominator
        force = np.zeros_like(position)
        length = bend.edge_length[:, edge, None]
        force[:, middle] = np.divide(gradient, length, out=np.zeros_like(gradient), where=valid[:, middle, None])
        return force

    force_start = endpoint(after, left, 1)
    force_end = endpoint(before, right, -1)
    force_middle = -(force_start + force_end)
    node_force = force_middle.copy()
    node_force[:, start[left]] += force_start[:, middle]
    node_force[:, end[right]] += force_end[:, middle]
    reaction = np.where(fixed[..., None], -node_force, 0)
    return CableBendPlasticity(valid, yielded, curvature, trial, moment, updated, next_history,
                               force_start, force_middle, force_end, node_force, reaction)
