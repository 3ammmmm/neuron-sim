"""Batched maximal-coordinate planar joint velocity projection."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math


class PlanarResult(NamedTuple):
    anchors: np.ndarray
    frame: np.ndarray
    error: np.ndarray
    row_velocity: np.ndarray
    bias: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    no_response: np.ndarray


def run(xpos, xquat, local_anchor, local_frame, velocity, omega, inv_inertia, inv_mass,
        beta, dt, valid) -> PlanarResult:
    """Project one pair per environment, without advancing the poses.

    Body vectors (nenv, 2, 3) refer to centers of mass. Unit wxyz xquat
    maps local anchors and local_frame (nenv, 2, 2, 3) to world space.
    Each frame gives two ordered in-plane directions. Returned world rows
    are the first tangent, orthogonalized second tangent and unit normal.
    Speeds and symmetric PSD inverse inertias (nenv, 2, 3, 3) are world-space.
    Zero inverse mass (nenv, 2) and inertia prescribe an end's input motion.

    Rows measure the anchor gap along normal 0 and normal 1 along the two
    tangents of end 0. Differentiating normal 0 adds the gap to its lever.
    Solve response @ impulse = -row_velocity - beta/dt * error. Scalars
    beta, positive dt and boolean valid broadcast to (nenv,).

    Disabled pairs, direction lengths below 1e-15, frame sines or normal
    dot products <= sqrt(eps), and numerically singular responses give
    zero bias and impulse and unchanged speeds. Degenerate frames return
    zero rows for that end. No partial or regularized solve is applied.
    """
    dtype = xpos.dtype
    fields = (xquat, local_anchor, local_frame, velocity, omega, inv_inertia, inv_mass)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 arrays')
    batch = (len(xpos),)
    valid = np.broadcast_to(valid, batch)
    beta = np.broadcast_to(np.asarray(beta, dtype=dtype), batch)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), batch)
    if valid.dtype != np.bool_ or np.any(valid & ~(dt > 0)):
        raise ValueError('expected boolean valid and positive dt for participating pairs')

    eps = np.finfo(dtype).eps
    unit, length = _math.normalize_with_norm(local_frame)
    first = unit[:, :, 0]
    axis, sine = _math.normalize_with_norm(np.cross(first, unit[:, :, 1]))
    usable = np.all(length >= 1e-15, axis=-1) & (sine > np.sqrt(eps))
    basis = np.stack((first, np.cross(axis, first), axis), axis=2)
    frame = np.where(usable[..., None, None], _math.rotate(basis, xquat[:, :, None]), 0)
    normal = frame[:, 0, 2]
    other = frame[:, 1, 2]
    tangents = frame[:, 0, :2]
    arm = _math.rotate(local_anchor, xquat)
    anchors = xpos + arm
    gap = anchors[:, 1] - anchors[:, 0]
    distance = np.sum(normal * gap, axis=-1)
    tilt = np.einsum('eri,ei->er', tangents, other)
    error = np.column_stack((distance, tilt))

    lever = np.stack((arm[:, 0] + gap, arm[:, 1]), axis=1)
    angular = np.empty((len(xpos), 2, 3, 3), dtype=dtype)
    angular[:, :, 0] = np.cross(lever, normal[:, None])
    angular[:, :, 1:] = np.cross(other[:, None], tangents)[:, None]
    rates = np.einsum('ebri,ebi->ebr', angular, omega)
    rates[:, :, 0] += np.einsum('ei,ebi->eb', normal, velocity)
    row_velocity = rates[:, 1] - rates[:, 0]
    response = (angular @ inv_inertia @ angular.swapaxes(-1, -2)).sum(axis=1)
    response[:, 0, 0] += inv_mass.sum(axis=1) * np.sum(normal * normal, axis=1)

    spectrum = np.linalg.eigvalsh(response)
    aligned = np.sum(normal * other, axis=1) > np.sqrt(eps)
    active = valid & aligned & (spectrum[:, 0] > 3 * eps * spectrum[:, -1])
    identity = np.eye(3, dtype=dtype)
    lower, failed = _chol.factor(np.where(active[:, None, None], response, identity))
    active &= ~failed
    gain = np.divide(beta, dt, out=np.zeros_like(beta), where=active)
    bias = gain[:, None] * error
    rhs = np.where(active[:, None], -row_velocity - bias, 0)
    impulse = _chol.solve(np.where(active[:, None, None], lower, identity), rhs)

    pair = np.stack((-impulse, impulse), axis=1)
    force = pair[:, :, :1] * normal[:, None]
    torque = np.einsum('ebri,ebr->ebi', angular, pair)
    linear = velocity + inv_mass[..., None] * force
    spin = omega + np.einsum('ebij,ebj->ebi', inv_inertia, torque)
    moving = active[:, None, None]
    linear = np.where(moving & (inv_mass[..., None] != 0), linear, velocity)
    spin = np.where(moving & np.any(inv_inertia, axis=(-2, -1))[..., None], spin, omega)
    return PlanarResult(anchors, frame, error, row_velocity, bias, response, impulse, linear, spin, ~active)
