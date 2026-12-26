"""Rotation-minimizing frames and material angles on open cable chains."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.cable.core.cable_bending_geometry import reference as cable_bending_geometry
from neuron_sim.cable.core.cable_twist import reference as cable_twist


class CableFrames(NamedTuple):
    tangent: np.ndarray
    reference: np.ndarray
    director: np.ndarray
    binormal: np.ndarray
    frame_valid: np.ndarray
    hinge_valid: np.ndarray
    twist: np.ndarray


def run(position, edges, initial, spin=0, previous: CableFrames | None = None) -> CableFrames:
    """Transport a transverse reference, then apply absolute right-handed spins.

    Positions are (nenv, nnode, 3), edges (nedge, 2). Initial directions
    broadcast to (nenv, nchain, 3) in ascending start-node order, spins to
    (nenv, nedge) in radians. Only hinge_valid and twist use node slots.
    Pass the previous result in the same indexing to orient the seed and
    unwrap each hinge (less than pi change per step). Without history the
    recovered angle is principal. Never flip individual transported axes.

    Zero lengths break the chain. Restart from the seed, or the old reference
    if the seed is axial. At an unresolved reversal prefer the old reference,
    otherwise keep the incoming reference. Neither break defines a hinge.
    """
    bend = cable_bending_geometry.run(position, edges)
    tangent = bend.tangent
    start, end = edges.T
    outgoing = np.full(position.shape[1], -1, dtype=np.intp)
    outgoing[start] = np.arange(len(edges))
    roots = np.setdiff1d(start, end)
    seeds = np.broadcast_to(np.asarray(initial, position.dtype), (len(position), len(roots), 3))
    phase = np.broadcast_to(np.asarray(spin, position.dtype), bend.edge_valid.shape)
    rotation = _math.axis_angle_to_quat(bend.direction, bend.angle)
    reference = np.zeros_like(tangent)
    frame_valid = np.zeros_like(bend.edge_valid)
    hinge_valid = np.zeros_like(bend.direction_valid)
    visited = 0
    for chain, root in enumerate(roots):
        edge = outgoing[root]
        parent = None
        while edge >= 0:
            visited += 1
            node = start[edge]
            axis = tangent[:, edge]
            seed, _, usable = cable_twist._frame(axis, seeds[:, chain])
            if previous is not None:
                old, _, known = cable_twist._frame(axis, previous.reference[:, edge])
                seed = np.where((_math._dot(seed, old) < 0)[:, None], -seed, seed)
                seed = np.where(usable[:, None], seed, old)
            if parent is not None:
                incoming = reference[:, parent]
                moved = _math.rotate(incoming, rotation[:, node])
                resolved = bend.direction_valid[:, node] | (_math._dot(tangent[:, parent], axis) > 0)
                fallback = incoming
                if previous is not None:
                    fallback = np.where(known[:, None], old, incoming)
                moved = np.where(resolved[:, None], moved, fallback)
                seed = np.where(frame_valid[:, parent, None], moved, seed)
                hinge_valid[:, node] = frame_valid[:, parent] & resolved & bend.edge_valid[:, edge]
            reference[:, edge], _, frame_valid[:, edge] = cable_twist._frame(axis, seed)
            parent, edge = edge, outgoing[end[edge]]
    if visited != len(edges):
        raise ValueError('expected open cable chains, not cycles')

    radial = np.cos(phase)[..., None] * reference + np.sin(phase)[..., None] * np.cross(tangent, reference)
    director, binormal, _ = cable_twist._frame(tangent, radial)
    incoming = np.zeros_like(position)
    incoming[:, end] = director
    moved = _math.rotate(incoming[:, start], rotation[:, start])
    angle = np.zeros_like(bend.angle)
    angle[:, start] = np.arctan2(_math._dot(tangent, np.cross(moved, director)), _math._dot(moved, director))
    if previous is not None:
        turns = np.rint((previous.twist - angle) / (2 * np.pi))
        angle = np.where(previous.hinge_valid, angle + 2 * np.pi * turns, angle)
    twist = np.where(hinge_valid, angle, 0)
    return CableFrames(tangent, reference, director, binormal, frame_valid, hinge_valid, twist)
