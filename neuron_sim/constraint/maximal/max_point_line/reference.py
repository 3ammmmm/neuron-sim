"""Two transverse constraints between a body-fixed line and a moving point."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math


class PointLineResult(NamedTuple):
    anchors: np.ndarray
    frame: np.ndarray
    error: np.ndarray
    row_velocity: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    no_response: np.ndarray


def run(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass,
        beta, dt, valid=True) -> PointLineResult:
    """Project velocities and drift one pair per environment, without external loads.

    COM vectors are (nenv, 2, 3), unit wxyz quaternions map local to world.
    Local anchors specify line origin on end 0 and point on end 1. Frame rows
    are the normalized local_axis (nenv, 3) and two normals, all rotated by
    end 0. Geometry and row rates refer to the input state. Impulse is on
    end 1 in the two normal directions. The moving normals contribute the
    full anchor gap to end 0's moment arm, placing both impulses at the point.

    Velocities and inverse inertias are world-space. Zero inverse mass and
    inertia prescribe an unchanged end. Boolean valid, beta and positive dt
    broadcast per pair. Disabled or rank-deficient pairs keep both states.
    """
    dtype = xpos.dtype
    fields = (xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 arrays')
    batch = (len(xpos),)
    valid = np.broadcast_to(valid, batch)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), batch)
    beta = np.broadcast_to(np.asarray(beta, dtype=dtype), batch)
    if valid.dtype != np.bool_ or np.any(valid & ~(dt > 0)):
        raise ValueError('expected boolean valid and positive active dt')
    if np.any(valid & ~np.any(local_axis, axis=-1)):
        raise ValueError('expected a nonzero line axis')

    offset = _math.rotate(local_anchor, xquat)
    anchors = xpos + offset
    frame = _math.rotate(_math.make_frame(local_axis), xquat[:, :1])
    normals = frame[:, 1:]
    error = np.einsum('eri,ei->er', normals, anchors[:, 1] - anchors[:, 0])
    arms = np.stack((xpos[:, 1] - xpos[:, 0] + offset[:, 1], offset[:, 1]), axis=1)
    speeds = velocity + np.cross(omega, arms)
    row_velocity = np.einsum('eri,ei->er', normals, speeds[:, 1] - speeds[:, 0])
    moments = np.cross(arms[:, :, None], normals[:, None])
    response = inv_mass.sum(axis=1)[:, None, None] * (normals @ normals.swapaxes(-1, -2))
    response += (moments @ inv_inertia @ moments.swapaxes(-1, -2)).sum(axis=1)

    spectrum = np.linalg.eigvalsh(response)
    active = valid & (spectrum[:, 0] > 2 * np.finfo(dtype).eps * spectrum[:, 1])
    identity = np.eye(2, dtype=dtype)
    lower, failed = _chol.factor(np.where(active[:, None, None], response, identity))
    active &= ~failed
    gain = np.divide(beta, dt, where=active, out=np.zeros_like(dt))
    rhs = np.where(active[:, None], -row_velocity - gain[:, None] * error, 0)
    impulse = _chol.solve(np.where(active[:, None, None], lower, identity), rhs)

    push = np.einsum('er,eri->ei', impulse, normals)
    pair = np.stack((-push, push), axis=1)
    moving = active[:, None] & ((inv_mass > 0) | np.any(inv_inertia, axis=(-2, -1)))
    mask = moving[..., None]
    linear = np.where(mask, velocity + inv_mass[..., None] * pair, velocity)
    spin = np.where(mask, omega + np.einsum('ebij,ebj->ebi', inv_inertia, np.cross(arms, pair)), omega)
    step = np.where(moving, dt[:, None], 0)
    position = np.where(mask, xpos + step[..., None] * linear, xpos)
    axis, speed = _math.normalize_with_norm(spin)
    delta = _math.axis_angle_to_quat(axis, step * speed)
    orientation = np.where(mask, _math.normalize(_math.quat_mul(delta, xquat)), xquat)
    return PointLineResult(anchors, frame, error, row_velocity, response, impulse, linear, spin,
                           position, orientation, ~active)
