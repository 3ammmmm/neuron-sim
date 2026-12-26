"""Two-row compliant alignment of directed body axes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math


class AxisAlignmentResult(NamedTuple):
    axes: np.ndarray
    tangents: np.ndarray
    error: np.ndarray
    relative_velocity: np.ndarray
    bias: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    angular_impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    no_response: np.ndarray


def run(xpos, xquat, local_axis, velocity, omega, inv_inertia, beta, dt, compliance=0, valid=True):
    """Project a pair and drift its pose using the supplied free velocities.

    Body vectors are (nenv, 2, 3), unit wxyz orientations map body to world.
    Only local_axis and symmetric PSD inv_inertia (..., 3, 3) are body-local.
    Zero inverse inertia prescribes an end's state. Scalars broadcast to (nenv,).

    T spans the plane normal to axis 0. Project the shortest rotation 0->1
    and omega1 - omega0 onto T, leaving relative twist about axis 0 free.
    response includes compliance/dt**2. Parallel axes still resist tilt rate.
    Disabled pairs, missing axes, ambiguous opposite axes and rank loss before
    softening skip the whole step, returning zero impulses and unchanged state.
    """
    dtype = xpos.dtype
    count = len(xpos)
    fields = (xquat, local_axis, velocity, omega, inv_inertia)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 body arrays')
    if (xquat.shape != (count, 2, 4) or inv_inertia.shape != (count, 2, 3, 3)
            or any(field.shape != (count, 2, 3) for field in (xpos, local_axis, velocity, omega))):
        raise ValueError('expected two bodies per environment')
    valid = np.broadcast_to(valid, (count,))
    beta, dt, compliance = (np.broadcast_to(np.asarray(value, dtype=dtype), (count,))
                            for value in (beta, dt, compliance))
    if valid.dtype != np.bool_ or np.any(valid & ~((dt > 0) & (compliance >= 0))):
        raise ValueError('expected boolean valid, positive dt and nonnegative compliance')

    rotation = _math.quat_to_mat(xquat)
    inverse = rotation @ inv_inertia @ rotation.swapaxes(-1, -2)
    unit, length = _math.normalize_with_norm(local_axis)
    axes = (rotation @ unit[..., None])[..., 0]
    basis = np.stack(_math.orthogonals(unit[:, 0]), axis=1)
    tangents = basis @ rotation[:, 0].swapaxes(1, 2)
    normal = np.cross(axes[:, 0], axes[:, 1])
    sine = _math.norm(normal)
    cosine = np.sum(axes[:, 0] * axes[:, 1], axis=1)
    angle = np.arctan2(sine, cosine)
    scale = np.divide(angle, sine, out=np.ones_like(angle), where=sine > 0)
    error = (tangents @ normal[..., None])[..., 0] * scale[:, None]
    relative = (tangents @ (omega[:, 1] - omega[:, 0])[..., None])[..., 0]

    rigid = tangents @ inverse.sum(axis=1) @ tangents.swapaxes(1, 2)
    spectrum = np.linalg.eigvalsh(rigid)
    eps = np.finfo(dtype).eps
    active = valid & (length >= 1e-15).all(axis=1) & ((cosine >= 0) | (sine > np.sqrt(eps)))
    active &= spectrum[:, 0] > 2 * eps * spectrum[:, 1]
    identity = np.eye(2, dtype=dtype)
    step = np.where(valid, dt, 1)
    softness = np.where(valid, compliance, 0) / step**2
    response = rigid + softness[:, None, None] * identity
    lower, failed = _chol.factor(np.where(active[:, None, None], response, identity))
    active &= ~failed
    bias = np.where(active, beta / step, 0)[:, None] * error
    rhs = np.where(active[:, None], -relative - bias, 0)
    impulse = _chol.solve(np.where(active[:, None, None], lower, identity), rhs)
    moment = (impulse[:, None] @ tangents)[:, 0]
    angular = np.stack((-moment, moment), axis=1)
    moving = active[:, None] & np.any(inv_inertia != 0, axis=(-2, -1))
    spin = np.where(moving[..., None], omega + (inverse @ angular[..., None])[..., 0], omega)
    direction, speed = _math.normalize_with_norm(spin)
    delta = _math.axis_angle_to_quat(direction, step[:, None] * speed)
    orientation = _math.normalize(_math.quat_mul(delta, xquat))
    position = xpos + step[:, None, None] * velocity
    return AxisAlignmentResult(axes, tangents, error, relative, bias, response, impulse, angular,
                               velocity.copy(), spin, np.where(moving[..., None], position, xpos),
                               np.where(moving[..., None], orientation, xquat), ~active)
