"""Batched fixed-frame projection for two maximal-coordinate bodies."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math


class FixedResult(NamedTuple):
    error: np.ndarray
    relative_velocity: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    no_response: np.ndarray


def _factor(response, valid):
    """Stop updating a pair at its first numerically zero Cholesky pivot."""
    work = response.copy()
    lower = np.zeros_like(work)
    inactive = ~valid
    cutoff = 6 * np.finfo(work.dtype).eps * np.max(np.abs(work), axis=(1, 2))
    for column in range(6):
        pivot = work[:, column, column]
        inactive |= pivot <= cutoff
        diagonal = np.sqrt(np.where(inactive, 1, pivot))
        lower[:, column, column] = diagonal
        tail = lower[:, column + 1:, column]
        np.divide(work[:, column + 1:, column], diagonal[:, None], out=tail, where=~inactive[:, None])
        work[:, column + 1:, column + 1:] -= tail[:, :, None] * tail[:, None, :]
    return lower, inactive


def run(xpos, xquat, local_pos, local_quat, ref_pos, ref_quat, velocity, omega, inv_inertia, inv_mass,
        beta, dt, valid) -> FixedResult:
    """Project frame 1 onto frame 0 composed with the reference transform.

    COM poses and body-local frames have shapes (nenv, 2, 3/4); reference
    poses (nenv, 3/4) are expressed in frame 0. Quaternions are wxyz, unit
    except that a nonzero reference quaternion may be scaled. COM velocities
    and spins (nenv, 2, 3) and inverse inertias (nenv, 2, 3, 3) are world
    quantities. Zero inverse mass (nenv, 2) and inverse inertia prescribe
    an end's motion. beta, dt and boolean participation valid broadcast to
    (nenv,); dt must be positive on participating pairs.

    Six-vectors are world linear then angular, actual minus target. Rotation
    error is the principal rotation vector (largest axis component positive
    at an exact half turn). The impulse acts on frame 1;
    the opposite wrench acts at the target on body 0. Disabled or numerically
    singular pairs keep diagnostics but return no_response, zero impulse and
    unchanged speeds. Neither poses nor input velocities are mutated.
    """
    dtype = xpos.dtype
    fields = (xquat, local_pos, local_quat, ref_pos, ref_quat, velocity, omega, inv_inertia, inv_mass)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 body and frame arrays')
    batch = (len(xpos),)
    valid = np.broadcast_to(valid, batch)
    beta = np.broadcast_to(np.asarray(beta, dtype=dtype), batch)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), batch)
    if valid.dtype != np.bool_ or np.any(valid & ~(dt > 0)):
        raise ValueError('expected boolean valid and positive dt for participating pairs')

    frame = _math.quat_mul(xquat, local_quat)
    arm = _math.rotate(local_pos, xquat)
    arm[:, 0] += _math.rotate(ref_pos, frame[:, 0])
    target = _math.quat_mul(frame[:, 0], _math.normalize(ref_quat))
    delta = _math.quat_mul(frame[:, 1], _math.quat_inv(target))
    largest = np.argmax(np.abs(delta[:, 1:]), axis=1, keepdims=True)
    tie = np.take_along_axis(delta[:, 1:], largest, axis=1)
    sign = np.where(delta[:, :1] == 0, tie, delta[:, :1])
    axis, angle = _math.quat_to_axis_angle(np.where(sign < 0, -delta, delta))
    points = xpos + arm
    error = np.concatenate((points[:, 1] - points[:, 0], axis * angle[:, None]), axis=1)
    speed = velocity + np.cross(omega, arm)
    relative = np.concatenate((speed[:, 1] - speed[:, 0], omega[:, 1] - omega[:, 0]), axis=1)

    identity = np.eye(3, dtype=dtype)
    skew = np.cross(identity, arm[..., None, :])
    coupling = -skew @ inv_inertia
    linear = inv_mass.sum(axis=1)[:, None, None] * identity + (coupling @ skew).sum(axis=1)
    cross = coupling.sum(axis=1)
    response = np.block([[linear, cross], [cross.swapaxes(1, 2), inv_inertia.sum(axis=1)]])

    lower, inactive = _factor(response, valid)
    gain = np.divide(beta, dt, out=np.zeros_like(beta), where=~inactive)
    rhs = -relative - gain[:, None] * error
    impulse = _chol.solve(lower, np.where(inactive[:, None], 0, rhs))

    pair = np.stack((-impulse, impulse), axis=1)
    updated = velocity + inv_mass[..., None] * pair[..., :3]
    torque = pair[..., 3:] + np.cross(arm, pair[..., :3])
    spin = omega + np.einsum('ebij,ebj->ebi', inv_inertia, torque)
    return FixedResult(error, relative, response, impulse, updated, spin, inactive)
