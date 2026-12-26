"""Four-row maximal-coordinate universal joint projection."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math


class UniversalJointResult(NamedTuple):
    anchors: np.ndarray
    axes: np.ndarray
    error: np.ndarray
    jacobian: np.ndarray
    relative_velocity: np.ndarray
    bias: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    no_response: np.ndarray


def run(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass,
        beta, dt, valid) -> UniversalJointResult:
    """Project one pair per environment without advancing the pose.

    Vectors have shape (nenv, 2, 3). Unit wxyz quaternions carry local
    COM offsets and material axes to world space. COM velocities, angular
    velocities and symmetric inverse inertias are world-space. A prescribed
    end has zero inverse mass and inertia. beta, dt and valid broadcast to
    (nenv,); enabled pairs require a positive step.

    J differentiates (anchor1 - anchor0, axis0 dot axis1) with respect to
    world twists ordered (v0, omega0, v1, omega1). response = J M^-1 J.T.
    Disabled pairs, missing or collinear axes and rank-deficient responses
    return no_response, zero bias and impulse, and unchanged velocities.
    """
    dtype = xpos.dtype
    fields = (xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 body arrays')
    count = len(xpos)
    valid = np.broadcast_to(valid, (count,))
    beta = np.broadcast_to(np.asarray(beta, dtype=dtype), (count,))
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (count,))
    if valid.dtype != np.bool_ or np.any(valid & ~(dt > 0)):
        raise ValueError('expected boolean valid and positive dt for participating pairs')

    arm = _math.rotate(local_anchor, xquat)
    anchors = xpos + arm
    unit, length = _math.normalize_with_norm(local_axis)
    axes = _math.rotate(unit, xquat)
    normal = np.cross(axes[:, 0], axes[:, 1])
    dot = np.sum(axes[:, 0] * axes[:, 1], axis=-1, keepdims=True)
    error = np.concatenate((anchors[:, 1] - anchors[:, 0], dot), axis=1)

    identity = np.eye(4, dtype=dtype)
    rows = np.zeros((count, 4, 2, 6), dtype=dtype)
    rows[:, :3, :, :3] = identity[:3, None, :3]
    rows[:, :3, :, 3:] = np.cross(arm[:, None], identity[:3, None, :3])
    rows[:, 3, :, 3:] = -normal[:, None]
    rows[:, :, 0] *= -1
    jacobian = rows.reshape(count, 4, 12)
    twist = np.concatenate((velocity, omega), axis=-1)
    relative = np.einsum('erbi,ebi->er', rows, twist)

    weighted = np.empty_like(rows)
    weighted[..., :3] = rows[..., :3] * inv_mass[:, None, :, None]
    weighted[..., 3:] = np.einsum('ebij,erbj->erbi', inv_inertia, rows[..., 3:])
    response = jacobian @ weighted.reshape(count, 4, 12).swapaxes(1, 2)

    eps = np.finfo(dtype).eps
    independent = np.sum(normal * normal, axis=1) > eps
    spectrum = np.linalg.eigvalsh(response)
    active = valid & independent & (length >= 1e-15).all(axis=1) & (spectrum[:, 0] > 4 * eps * spectrum[:, -1])
    lower, failed = _chol.factor(np.where(active[:, None, None], response, identity))
    active &= ~failed
    gain = np.divide(beta, dt, where=active, out=np.zeros_like(beta))
    bias = gain[:, None] * error
    rhs = np.where(active[:, None], -relative - bias, 0)
    impulse = _chol.solve(np.where(active[:, None, None], lower, identity), rhs)
    updated = twist + np.einsum('erbi,er->ebi', weighted, impulse)
    return UniversalJointResult(anchors, axes, error, jacobian, relative, bias, response, impulse,
                                updated[..., :3], updated[..., 3:], ~active)
