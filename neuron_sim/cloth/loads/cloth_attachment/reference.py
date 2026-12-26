"""Barycentric cloth attachments to moving anchor frames."""

from typing import NamedTuple

import numpy as np


class ClothAttachment(NamedTuple):
    point_position: np.ndarray
    point_velocity: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray
    anchor_force: np.ndarray
    anchor_torque: np.ndarray


def cloth_attachment(position, velocity, bindings, weights, anchor_position, anchor_velocity,
                     stiffness, damping, active=True, *, offset=0.0, angular_velocity=0.0) -> ClothAttachment:
    """Apply zero-rest-length vector springs and dashpots in world coordinates.

    Node and anchor states are (env, node, 3) and (env, anchor, 3). Each
    integer binding lists three node indices then one anchor index. Weights
    and current world offsets broadcast to (env, binding, 3); coefficients
    and active to (env, binding). Angular velocity broadcasts to anchor states.
    Anchor velocity is at the reference origin, torque is about that origin.
    Disabled rows may contain padding and return zero point fields.
    """
    dtype = position.dtype
    for points, speeds in ((position, velocity), (anchor_position, anchor_velocity)):
        if points.ndim != 3 or points.shape[-1] != 3 or speeds.shape != points.shape or len(points) != len(position):
            raise ValueError('expected matching (env, count, 3) states')
        if dtype not in (np.float32, np.float64) or points.dtype != dtype or speeds.dtype != dtype:
            raise TypeError('expected matching float32 or float64 states')
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 4 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (binding, 4) indices')
    shape = (len(position), len(bindings))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected a boolean active mask')
    env, row = np.nonzero(active)
    nodes, anchors = bindings[row, :3], bindings[row, 3]
    if (np.any(nodes < 0) or np.any(nodes >= position.shape[1])
            or np.any(anchors < 0) or np.any(anchors >= anchor_position.shape[1])):
        raise IndexError('active binding index out of range')
    if np.any(np.diff(np.sort(nodes, axis=1), axis=1) == 0):
        raise ValueError('expected three distinct face vertices')
    bary = np.broadcast_to(np.asarray(weights, dtype=dtype), (*shape, 3))[active]
    if not np.all((bary >= 0) & (bary <= 1)) or np.any(abs(bary.sum(axis=1) - 1) > 3 * np.finfo(dtype).eps):
        raise ValueError('expected barycentric weights in [0, 1] summing to one')

    def coefficient(value):
        field = np.broadcast_to(np.asarray(value, dtype=dtype), shape)[active]
        if not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError('expected finite nonnegative active coefficients')
        return field[:, None]

    vertices = (env[:, None], nodes)
    targets = (env, anchors)
    point_position = np.zeros((*shape, 3), dtype=dtype)
    point_velocity = np.zeros_like(point_position)
    point_force = np.zeros_like(point_position)
    point_position[active] = (bary[..., None] * position[vertices]).sum(axis=1)
    point_velocity[active] = (bary[..., None] * velocity[vertices]).sum(axis=1)
    arm = np.broadcast_to(np.asarray(offset, dtype=dtype), point_position.shape)[active]
    omega = np.broadcast_to(np.asarray(angular_velocity, dtype=dtype), anchor_position.shape)[targets]
    gap = anchor_position[targets] + arm - point_position[active]
    relative = anchor_velocity[targets] + np.cross(omega, arm) - point_velocity[active]
    force = coefficient(stiffness) * gap + coefficient(damping) * relative
    point_force[active] = force
    node_force = np.zeros_like(position)
    anchor_force = np.zeros_like(anchor_position)
    anchor_torque = np.zeros_like(anchor_position)
    np.add.at(node_force, vertices, bary[..., None] * force[:, None, :])
    np.add.at(anchor_force, targets, -force)
    np.add.at(anchor_torque, targets, np.cross(arm, -force))
    return ClothAttachment(point_position, point_velocity, point_force, node_force, anchor_force, anchor_torque)
