"""Directional drag on body-mounted samples in an affine flow."""

from typing import NamedTuple

import numpy as np


class BodyDragView(NamedTuple):
    relative_velocity: np.ndarray
    point_force: np.ndarray
    body_force: np.ndarray
    body_torque: np.ndarray
    body_power: np.ndarray


def body_drag_view(xpos, xmat, xipos, com_velocity, angular_velocity, body_id, local_pos,
                   material_mat, linear, quadratic, flow_velocity, flow_gradient) -> BodyDragView:
    """Return world point velocities relative to fluid, forces and COM loads.

    Body vectors (E,B,3) are world quantities; xmat (E,B,3,3) maps body to
    world. body_id (P,) indexes the supplied body rows. local_pos is measured
    from the body origin; material_mat columns are orthonormal axes in that
    body. Sample vectors and matrices broadcast to (E,P,3) and (E,P,3,3).
    Nonnegative linear and quadratic coefficients act per material axis.
    World flow at x is flow_velocity (E,3) + flow_gradient (E,3,3) @ x.
    body_power (E,B) is signed relative work per time, not lab-frame work.
    """
    dtype = xpos.dtype
    if xpos.ndim != 3 or xpos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 xpos of shape (E,B,3)')
    nenv, nbody, _ = xpos.shape
    for field, shape in ((xmat, xpos.shape + (3,)), (xipos, xpos.shape), (com_velocity, xpos.shape),
                         (angular_velocity, xpos.shape), (flow_velocity, (nenv, 3)), (flow_gradient, (nenv, 3, 3))):
        if field.shape != shape or field.dtype != dtype:
            raise ValueError('inconsistent body or flow shape or precision')
    body_id = np.asarray(body_id)
    if body_id.ndim != 1 or body_id.dtype.kind not in 'iu' or np.any((body_id < 0) | (body_id >= nbody)):
        raise ValueError('expected a vector of valid body indices')
    shape = (nenv, body_id.size, 3)
    local_pos, linear, quadratic = (np.broadcast_to(np.asarray(value, dtype=dtype), shape)
                                    for value in (local_pos, linear, quadratic))
    material_mat = np.broadcast_to(np.asarray(material_mat, dtype=dtype), shape + (3,))
    if not (np.all(linear >= 0) and np.all(quadratic >= 0)):
        raise ValueError('drag coefficients must be nonnegative')

    rotation = xmat[:, body_id]
    offset = np.einsum('...ij,...j->...i', rotation, local_pos)
    origin = xpos[:, body_id]
    arm = (origin - xipos[:, body_id]) + offset
    velocity = com_velocity[:, body_id] + np.cross(angular_velocity[:, body_id], arm)
    flow = flow_velocity[:, None] + np.einsum('eij,epj->epi', flow_gradient, origin + offset)
    relative = velocity - flow
    axes = rotation @ material_mat
    speed = np.einsum('...ij,...i->...j', axes, relative)
    drag = -(linear + quadratic * np.abs(speed)) * speed
    force = np.einsum('...ij,...j->...i', axes, drag)

    body_force = np.zeros_like(xpos)
    body_torque = np.zeros_like(xpos)
    body_power = np.zeros((nenv, nbody), dtype=dtype)
    target = (slice(None), body_id)
    np.add.at(body_force, target, force)
    np.add.at(body_torque, target, np.cross(arm, force))
    np.add.at(body_power, target, np.sum(drag * speed, axis=-1))
    return BodyDragView(relative, force, body_force, body_torque, body_power)
