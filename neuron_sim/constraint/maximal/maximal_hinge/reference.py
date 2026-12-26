"""Batched five-row velocity projection for a maximal-coordinate hinge."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math


class HingeResult(NamedTuple):
    anchors: np.ndarray
    axes: np.ndarray
    error: np.ndarray
    relative_velocity: np.ndarray
    bias: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    no_response: np.ndarray


def run(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid) -> HingeResult:
    """Project one pair per environment without integrating its pose.

    Vectors are (nenv, 2, 3), unit wxyz quaternions (nenv, 2, 4). Positions
    and anchor offsets refer to the COM. Velocities and symmetric PSD inverse
    inertias (nenv, 2, 3, 3) are world-space. Zero inverse mass (nenv, 2)
    and zero inverse inertia prescribe an end's motion. beta, positive dt
    and boolean valid broadcast to (nenv,).

    Rows 0:3 measure anchor 1 minus anchor 0. Rows 3:5 measure axis 1
    dotted with the two local orthogonals of axis 0 carried by body 0.
    Their derivatives are (axis1 x tangent) dot (omega1 - omega0).
    This chart requires local axis lengths >= 1e-15 and normalized world
    axes with dot > sqrt(machine epsilon), excluding the other hemisphere.

    response @ impulse = -relative_velocity - bias, bias = beta * error / dt.
    Disabled, out-of-chart or numerically rank-deficient pairs return
    no_response, zero bias and impulse, and unchanged velocities.
    """
    dtype = xpos.dtype
    fields = (xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 body arrays')
    batch = (len(xpos),)
    valid = np.broadcast_to(valid, batch)
    beta = np.broadcast_to(np.asarray(beta, dtype=dtype), batch)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), batch)
    if valid.dtype != np.bool_ or np.any(valid & ~(dt > 0)):
        raise ValueError('expected boolean valid and positive dt for participating pairs')

    arm = _math.rotate(local_anchor, xquat)
    anchors = xpos + arm
    unit, length = _math.normalize_with_norm(local_axis)
    axes = _math.rotate(unit, xquat)
    tangents = _math.rotate(np.stack(_math.orthogonals(unit[:, 0]), axis=1), xquat[:, :1])
    tilt = np.sum(tangents * axes[:, 1:2], axis=-1)
    error = np.concatenate((anchors[:, 1] - anchors[:, 0], tilt), axis=1)
    angular_rows = np.cross(axes[:, 1:2], tangents)
    point_speed = velocity + np.cross(omega, arm)
    tilt_speed = np.einsum('eij,ej->ei', angular_rows, omega[:, 1] - omega[:, 0])
    relative = np.concatenate((point_speed[:, 1] - point_speed[:, 0], tilt_speed), axis=1)

    identity = np.eye(5, dtype=dtype)
    moment = np.cross(arm[:, :, None], identity[:3, :3])
    rows = np.concatenate((moment, np.broadcast_to(angular_rows[:, None], (*arm.shape[:2], 2, 3))), axis=2)
    response = (rows @ inv_inertia @ rows.swapaxes(-1, -2)).sum(axis=1)
    response[:, :3, :3] += inv_mass.sum(axis=1)[:, None, None] * identity[:3, :3]

    eps = np.finfo(dtype).eps
    aligned = np.sum(axes[:, 0] * axes[:, 1], axis=1) > np.sqrt(eps)
    spectrum = np.linalg.eigvalsh(response)
    active = valid & aligned & np.all(length >= 1e-15, axis=1) & (spectrum[:, 0] > 5 * eps * spectrum[:, -1])
    lower, failed = _chol.factor(np.where(active[:, None, None], response, identity))
    active &= ~failed
    gain = np.divide(beta, dt, out=np.zeros_like(beta), where=active)
    bias = gain[:, None] * error
    rhs = np.where(active[:, None], -relative - bias, 0)
    impulse = _chol.solve(np.where(active[:, None, None], lower, identity), rhs)

    pair = np.stack((-impulse, impulse), axis=1)
    linear = velocity + inv_mass[..., None] * pair[..., :3]
    torque = np.einsum('ebij,ebi->ebj', rows, pair)
    spin = omega + np.einsum('ebij,ebj->ebi', inv_inertia, torque)
    return HingeResult(anchors, axes, error, relative, bias, response, impulse, linear, spin, ~active)
