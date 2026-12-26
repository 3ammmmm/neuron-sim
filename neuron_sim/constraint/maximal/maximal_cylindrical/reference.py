"""Coupled cylindrical joint projection and maximal-coordinate pose step."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math


class CylindricalResult(NamedTuple):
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
    xpos: np.ndarray
    xquat: np.ndarray
    no_response: np.ndarray


def run(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass,
        beta, dt, valid) -> CylindricalResult:
    """Project one pair per environment, then advance dynamic ends.

    Vectors are (nenv, 2, 3); unit wxyz poses map local COM offsets and
    axes to world space. Velocities and symmetric PSD inverse inertias are
    world-space. Zero inverse mass and inertia prescribe an end's twist
    without advancing its pose. beta, dt and valid broadcast to (nenv,).

    Pre-step errors project anchor1 - anchor0 and axis1 onto the two
    material tangents of axis0. J differentiates them in (v0,w0,v1,w1)
    order. Disabled, invalid-axis, opposite-hemisphere and singular pairs
    preserve state and return zero bias and impulse with no_response set.
    """
    dtype = xpos.dtype
    fields = (xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 body arrays')
    count = len(xpos)
    valid = np.broadcast_to(valid, (count,))
    beta = np.broadcast_to(np.asarray(beta, dtype=dtype), (count,))
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (count,))
    if valid.dtype != np.bool_ or np.any(valid & (~np.isfinite(dt) | (dt <= 0))):
        raise ValueError('expected boolean valid and finite positive dt for participating pairs')

    arm = _math.rotate(local_anchor, xquat)
    anchors = xpos + arm
    separation = anchors[:, 1] - anchors[:, 0]
    finite = np.isfinite(local_axis).all(axis=-1)
    unit, length = _math.normalize_with_norm(np.where(finite[..., None], local_axis, 0))
    axes = _math.rotate(unit, xquat)
    tangent = _math.rotate(np.stack(_math.orthogonals(unit[:, 0]), axis=1), xquat[:, :1])
    error = (np.stack((separation, axes[:, 1]), axis=1) @ tangent.swapaxes(1, 2)).reshape(count, 4)

    rows = np.zeros((count, 4, 2, 6), dtype=dtype)
    rows[:, :2, :, :3] = tangent[:, :, None]
    rows[:, :2, 0, 3:] = np.cross((arm[:, 0] + separation)[:, None], tangent)
    rows[:, :2, 1, 3:] = np.cross(arm[:, 1:2], tangent)
    rows[:, 2:, :, 3:] = np.cross(axes[:, 1:2], tangent)[:, :, None]
    rows[:, :, 0] *= -1
    jacobian = rows.reshape(count, 4, 12)
    twist = np.concatenate((velocity, omega), axis=-1)
    relative = np.einsum('erbi,ebi->er', rows, twist)
    weighted = np.empty_like(rows)
    weighted[..., :3] = rows[..., :3] * inv_mass[:, None, :, None]
    weighted[..., 3:] = np.einsum('ebij,erbj->erbi', inv_inertia, rows[..., 3:])
    response = jacobian @ weighted.reshape(count, 4, 12).swapaxes(1, 2)

    eps = np.finfo(dtype).eps
    aligned = np.sum(axes[:, 0] * axes[:, 1], axis=1) > np.sqrt(eps)
    spectrum = np.linalg.eigvalsh(response)
    active = valid & aligned & (length >= 1e-15).all(axis=1) & (spectrum[:, 0] > 4 * eps * spectrum[:, -1])
    identity = np.eye(4, dtype=dtype)
    lower, failed = _chol.factor(np.where(active[:, None, None], response, identity))
    active &= ~failed
    bias = np.divide(beta, dt, out=np.zeros_like(beta), where=active)[:, None] * error
    rhs = np.where(active[:, None], -relative - bias, 0)
    impulse = _chol.solve(np.where(active[:, None, None], lower, identity), rhs)

    dynamic = active[:, None] & ((inv_mass != 0) | np.any(inv_inertia != 0, axis=(2, 3)))
    mask = dynamic[..., None]
    change = np.einsum('erbi,er->ebi', weighted, impulse)
    updated = np.where(mask, twist + change, twist)
    linear, spin = updated[..., :3], updated[..., 3:]
    step = np.where(active, dt, 0)[:, None]
    position = np.where(mask, xpos + step[..., None] * linear, xpos)
    direction, speed = _math.normalize_with_norm(spin)
    delta = _math.axis_angle_to_quat(direction, step * speed)
    orientation = np.where(mask, _math.normalize(_math.quat_mul(delta, xquat)), xquat)
    return CylindricalResult(anchors, axes, error, jacobian, relative, bias, response, impulse,
                             linear, spin, position, orientation, ~active)
