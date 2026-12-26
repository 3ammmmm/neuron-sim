"""Nonlinear position sweeps over a graph of COM-relative point anchors."""

from typing import NamedTuple

import numpy as np

from neuron_sim.constraint.maximal.maximal_ball_joint import reference as maximal_ball_joint
from neuron_sim.primitives.vector_math import reference as _math


class PositionProjectionResult(NamedTuple):
    xpos: np.ndarray
    xquat: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    residual: np.ndarray


def run(xpos, xquat, velocity, omega, inv_mass, inv_inertia, body_id, local_anchor,
        iterations, valid=True) -> PositionProjectionResult:
    """Sweep in body_id order, committing each pair before the next solve.

    World COM positions and speeds are (nenv, nbody, 3); unit wxyz xquat
    maps body to world. Inverse masses and BODY-frame inverse inertias
    broadcast to (nenv, nbody) and (nenv, nbody, 3, 3); both zero fix a body.
    Static body_id (nlink, 2) selects distinct ends. Body-frame local_anchor
    and boolean valid broadcast to (nenv, nlink, 2, 3) and (nenv, nlink).
    Disabled or singular pairs make no correction. Residual is the final
    world anchor difference (end 1 minus end 0) for every link, even if
    disabled or iterations is zero. Inputs and physical speeds are unchanged.
    """
    dtype = xpos.dtype
    fields = (xquat, velocity, omega, inv_mass, inv_inertia, local_anchor)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 arrays')
    nenv, nbody, width = xpos.shape
    if width != 3 or xquat.shape != (nenv, nbody, 4) or velocity.shape != xpos.shape or omega.shape != xpos.shape:
        raise ValueError('expected three-vector body fields and wxyz quaternions')
    body_id = np.asarray(body_id)
    if body_id.ndim != 2 or body_id.shape[1] != 2 or not np.issubdtype(body_id.dtype, np.integer):
        raise ValueError('expected two integer body indices per link')
    if np.any((body_id < 0) | (body_id >= nbody)) or np.any(body_id[:, 0] == body_id[:, 1]):
        raise ValueError('expected distinct in-range bodies per link')
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    inv_mass = np.broadcast_to(inv_mass, (nenv, nbody))
    inv_inertia = np.broadcast_to(inv_inertia, (nenv, nbody, 3, 3))
    local_anchor = np.broadcast_to(local_anchor, (nenv, len(body_id), 2, 3))
    valid = np.broadcast_to(valid, (nenv, len(body_id)))
    if valid.dtype != np.bool_ or np.any(inv_mass < 0):
        raise ValueError('expected boolean valid and nonnegative inverse masses')

    position, orientation = xpos.copy(), xquat.copy()
    zero = np.zeros((nenv, 2, 3), dtype=dtype)
    for _ in range(iterations):
        for link, ends in enumerate(body_id):
            quat = orientation[:, ends]
            rotation = _math.quat_to_mat(quat)
            world = rotation @ inv_inertia[:, ends] @ rotation.swapaxes(-1, -2)
            correction = maximal_ball_joint.run(
                position[:, ends], quat, local_anchor[:, link], zero, zero, world,
                inv_mass[:, ends], beta=1, dt=1, valid=valid[:, link],
            )
            position[:, ends] += correction.velocity
            axis, angle = _math.normalize_with_norm(correction.omega)
            delta = _math.axis_angle_to_quat(axis, angle)
            updated = _math.normalize(_math.quat_mul(delta, quat))
            orientation[:, ends] = np.where(angle[..., None] > 0, updated, quat)

    anchors = position[:, body_id] + _math.rotate(local_anchor, orientation[:, body_id])
    residual = anchors[:, :, 1] - anchors[:, :, 0]
    return PositionProjectionResult(position, orientation, velocity.copy(), omega.copy(), residual)
