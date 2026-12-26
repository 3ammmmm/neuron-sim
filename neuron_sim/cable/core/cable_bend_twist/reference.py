"""Coupled bending and torsion of directed cable segments."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.cable.core.cable_twist import reference as cable_twist
from neuron_sim.cable.core.cable_bending_geometry import reference as geometry


class CableBendTwist(NamedTuple):
    hinge_valid: np.ndarray
    strain: np.ndarray
    moment: np.ndarray
    energy: np.ndarray
    hinge_torque: np.ndarray
    edge_torque: np.ndarray
    node_torque: np.ndarray
    reaction: np.ndarray


def run(position, edges, material, stiffness, rest_strain=0, fixed=False) -> CableBendTwist:
    """Evaluate hinge energy (J) and restoring couples (Nm), without advancing.

    Positions (nenv, nnode, 3), directed edges (nedge, 2) and transverse
    material directions (nenv, nedge, 3) follow cable_twist. Use e.g. the
    director from cable_frame_transport. Rest strain, symmetric stiffness
    and fixed flags broadcast over nodes with tails (3,), (3,3) and ().

    Project the unit tangent jump onto the incoming director and binormal
    transported halfway around the bend. The third strain is principal
    right-handed twist after full transport (radians, same branch as rest).
    moment is dE/dstrain. hinge_torque acts on the incoming frame in world
    coordinates, with its negative on the outgoing frame. For a relative
    rotation of the outgoing frame, curvature i = v.dot(d_i)/h has gradient
    v cross (d_i - curvature_i*b/2)/h; twist has gradient b/h. Here v is
    outgoing tangent, d_i an incoming axis, b the unit tangent bisector and
    h half the norm of the tangent sum. Straight hinges use the same limit.

    Only edge_torque uses edge slots. Split each edge couple equally between
    its endpoints (midpoint interpolation of nodal rotations). node_torque
    includes fixed nodes; reaction cancels it there. Missing frames and
    unresolved reversals suppress only the affected hinges.
    """
    bend = geometry.run(position, edges)
    dtype = position.dtype
    nodes = position.shape[:2]
    material = np.broadcast_to(np.asarray(material, dtype), bend.tangent.shape)
    rest = np.broadcast_to(np.asarray(rest_strain, dtype), position.shape)
    matrix = np.asarray(stiffness, dtype)
    fixed = np.broadcast_to(fixed, nodes)
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    if not np.isfinite(material).all() or not np.isfinite(rest).all():
        raise ValueError('expected finite material directions and rest strain')
    if (matrix.shape[-2:] != (3, 3) or not np.isfinite(matrix).all()
            or not np.array_equal(matrix, matrix.swapaxes(-1, -2))):
        raise ValueError('expected finite symmetric 3x3 stiffness')
    if np.any(np.linalg.eigvalsh(matrix) < -4 * np.finfo(dtype).eps * np.max(np.abs(matrix), axis=(-2, -1))[..., None]):
        raise ValueError('expected positive semidefinite stiffness')
    matrix = np.broadcast_to(matrix, (*nodes, 3, 3))

    director, binormal, usable = cable_twist._frame(bend.tangent, material)
    start, end = edges.T

    def scatter(values, indices):
        result = np.zeros((*nodes, *values.shape[2:]), values.dtype)
        result[:, indices] = values
        return result

    before = scatter(bend.tangent, end)
    after = scatter(bend.tangent, start)
    valid = scatter(usable, end) & scatter(usable, start)
    valid &= bend.direction_valid | (_math._dot(before, after) > 0)
    axes = scatter(np.stack((director, binormal), axis=-2), end)
    half = _math.axis_angle_to_quat(bend.direction, bend.angle * 0.5)
    transverse = _math.rotate(axes, half[..., None, :])
    curvature = _math._dot(transverse, (after - before)[..., None, :])
    moved = _math.rotate(transverse[..., 0, :], half)
    target = scatter(director, start)
    twist = np.arctan2(_math._dot(after, np.cross(moved, target)), _math._dot(moved, target))
    strain = np.where(valid[..., None], np.concatenate((curvature, twist[..., None]), axis=-1), 0)
    change = np.where(valid[..., None], strain - rest, 0)
    moment = (matrix @ change[..., None])[..., 0]
    energy = 0.5 * _math._dot(change, moment)

    length, bisector = geometry._normalize(before + after)
    gradient = np.sum(moment[..., :2, None] * axes, axis=-2)
    gradient -= 0.5 * _math._dot(moment[..., :2], curvature)[..., None] * bisector
    torque = np.cross(after, gradient) + moment[..., 2:] * bisector
    torque /= np.where(valid, 0.5 * length, 1)[..., None]
    edge = torque[:, end] - torque[:, start]
    node = 0.5 * (scatter(edge, start) + scatter(edge, end))
    reaction = np.where(fixed[..., None], -node, 0)
    return CableBendTwist(valid, strain, moment, energy, torque, edge, node, reaction)
