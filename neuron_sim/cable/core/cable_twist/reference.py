"""Material frames and torsional dynamics of directed cable chains."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry import reference as geometry


class CableTwist(NamedTuple):
    tangent: np.ndarray
    director: np.ndarray
    binormal: np.ndarray
    frame_valid: np.ndarray
    transported: np.ndarray
    hinge_valid: np.ndarray
    twist: np.ndarray
    spring_torque: np.ndarray
    damping_torque: np.ndarray
    edge_torque: np.ndarray
    next_omega: np.ndarray
    next_material: np.ndarray


def _dot(first, second):
    return np.sum(first * second, axis=-1)


def _frame(tangent, material):
    _, unit = geometry._normalize(material)
    sine, binormal = geometry._normalize(np.cross(tangent, unit))
    valid = sine > 4 * np.finfo(tangent.dtype).eps
    binormal[~valid] = 0
    _, director = geometry._normalize(np.cross(binormal, tangent))
    return director, binormal, valid


def run(position, edges, material, omega, stiffness, damping, inv_inertia, dt, fixed=False) -> CableTwist:
    """Advance spin at fixed geometry, with zero rest twist and angles in radians.

    Positions are (nenv, nnode, 3), directed edges (nedge, 2). Material
    references broadcast to (nenv, nedge, 3); omega (rad/s), inverse axial
    inertia, dt (s) and fixed broadcast to (nenv, nedge). Stiffness (Nm/rad)
    and damping (Nm s/rad) broadcast to node slots, as used for transported
    directors, hinge validity, principal twist and both incoming moments.
    The outgoing edge receives the opposite moment. Other fields index edges.

    Zero length or unresolved transverse reference disables a frame. An
    unresolved half-turn has no unique transport and disables only the hinge.
    Fixed, invalid and zero-step edges retain their input state; fixed edges
    still contribute their prescribed spin and report reaction loads.
    """
    bend = geometry.run(position, edges)
    tangent = bend.tangent
    dtype = position.dtype
    nodes = position.shape[:2]
    segments = tangent.shape[:2]

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    material = field(material, tangent.shape)
    omega = field(omega, segments)
    inv_inertia = field(inv_inertia, segments)
    dt = field(dt, segments)
    stiffness = field(stiffness, nodes)
    damping = field(damping, nodes)
    fixed = np.broadcast_to(fixed, segments)
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    for parameter in (stiffness, damping, inv_inertia, dt):
        if not np.all(np.isfinite(parameter) & (parameter >= 0)):
            raise ValueError('expected finite nonnegative coefficients and timestep')

    director, binormal, frame_valid = _frame(tangent, material)
    start, end = edges.T
    incoming = np.full(nodes[1], -1, dtype=np.intp)
    outgoing = np.full_like(incoming, -1)
    incoming[end] = outgoing[start] = np.arange(len(edges))
    middle = np.flatnonzero((incoming >= 0) & (outgoing >= 0))
    left, right = incoming[middle], outgoing[middle]
    before, after = tangent[:, left], tangent[:, right]
    axis = bend.direction[:, middle]
    resolved = bend.direction_valid[:, middle]
    valid = frame_valid[:, left] & frame_valid[:, right] & (resolved | (_dot(before, after) > 0))
    hinge_valid = np.zeros(nodes, dtype=bool)
    hinge_valid[:, middle] = valid

    source = director[:, left]
    along = _dot(source, axis)
    across = _dot(source, np.cross(axis, before))
    moved = along[..., None] * axis + across[..., None] * np.cross(axis, after)
    moved = np.where(resolved[..., None], moved, source)
    transported = np.zeros_like(position)
    transported[:, middle] = np.where(valid[..., None], moved, 0)
    target = director[:, right]
    angle = np.arctan2(_dot(after, np.cross(moved, target)), _dot(moved, target))
    twist = np.zeros(nodes, dtype=dtype)
    twist[:, middle] = np.where(valid, angle, 0)
    spring = stiffness * twist
    damper = np.zeros_like(twist)
    damper[:, middle] = np.where(valid, damping[:, middle] * (omega[:, right] - omega[:, left]), 0)
    moment = spring[:, middle] + damper[:, middle]
    torque = np.zeros_like(omega)
    torque[:, left] += moment
    torque[:, right] -= moment

    active = frame_valid & ~fixed & (dt != 0)
    next_omega = np.where(active, omega + dt * inv_inertia * torque, omega)
    spin = (dt * next_omega)[..., None]
    rotated = np.cos(spin) * director + np.sin(spin) * binormal
    updated, _, _ = _frame(tangent, rotated)
    next_material = np.where(active[..., None], updated, material)
    return CableTwist(tangent, director, binormal, frame_valid, transported, hinge_valid, twist,
                      spring, damper, torque, next_omega, next_material)
