"""Split-velocity PGS for point closures in maximal coordinates."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.constraint.maximal.maximal_loop_sweep.reference import maximal_loop_sweep


class LoopDriftResult(NamedTuple):
    error: np.ndarray
    impulse: np.ndarray
    pseudo_velocity: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    residual: np.ndarray


def pgs_loop_drift(xpos, xquat, velocity, omega, inv_mass, inv_inertia, body_id, local_anchor,
                   dt, beta, max_speed, iterations, valid=True) -> LoopDriftResult:
    """Freeze geometry, sweep link-major xyz equality rows, then commit once.

    World COM positions and physical velocities are (env, body, 3); unit
    wxyz maps body to world. Inverse mass and body-frame inverse inertia
    broadcast to (env, body) and (env, body, 3, 3). Both zero fix a body.
    Static body_id (link, 2) selects distinct bodies. Local COM offsets and
    valid broadcast to (env, link, 2, 3) and (env, link). Floating fields
    share xpos precision. Each active row targets -beta * error / dt,
    clamped to +/- max_speed. Impulses are signed (env, link, 3).

    Error and residual are world anchor 1 minus anchor 0 before and after
    correction, including disabled links. Pseudo velocity is world linear
    then angular (env, body, 6); physical velocities pass through unchanged.
    """
    dtype = xpos.dtype
    fields = (xquat, velocity, omega, inv_mass, inv_inertia, local_anchor)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 fields')
    if dt <= 0 or beta < 0 or max_speed < 0:
        raise ValueError('expected positive dt and nonnegative beta and max_speed')
    dt, beta, max_speed = map(dtype.type, (dt, beta, max_speed))
    nenv, nbody, _ = xpos.shape
    body_id = np.asarray(body_id)
    if body_id.ndim != 2 or body_id.shape[1] != 2 or not np.issubdtype(body_id.dtype, np.integer):
        raise ValueError('expected two integer body indices per link')
    nlink = len(body_id)
    inv_mass = np.broadcast_to(inv_mass, (nenv, nbody))
    inv_inertia = np.broadcast_to(inv_inertia, (nenv, nbody, 3, 3))
    local_anchor = np.broadcast_to(local_anchor, (nenv, nlink, 2, 3))
    valid = np.broadcast_to(valid, (nenv, nlink))
    if valid.dtype != np.bool_ or np.any(inv_mass < 0):
        raise ValueError('expected boolean valid and nonnegative inverse mass')

    rotation = _math.quat_to_mat(xquat)
    world = rotation @ inv_inertia @ rotation.swapaxes(-1, -2)
    arm = _math.rotate(local_anchor, xquat[:, body_id])
    anchors = xpos[:, body_id] + arm
    error = anchors[:, :, 1] - anchors[:, :, 0]
    bias = np.clip(beta * error / dt, -max_speed, max_speed).reshape(nenv, 3 * nlink)
    basis = np.eye(3, dtype=dtype)
    jac = np.empty((nenv, nlink, 3, 2, 6), dtype=dtype)
    jac[..., :3] = basis[:, None, :]
    jac[..., 3:] = np.cross(arm[:, :, None], basis[:, None, :])
    jac[..., 0, :] *= -1
    impulse, pseudo, _ = maximal_loop_sweep(
        inv_mass, world, np.zeros((nenv, nbody, 6), dtype=dtype), np.repeat(body_id, 3, axis=0),
        jac.reshape(nenv, 3 * nlink, 2, 6), bias, np.zeros_like(bias), np.repeat(valid, 3, axis=1), iterations,
    )

    position = xpos + dt * pseudo[..., :3]
    axis, speed = _math.normalize_with_norm(pseudo[..., 3:])
    delta = _math.axis_angle_to_quat(axis, dt * speed)
    rotated = _math.normalize(_math.quat_mul(delta, xquat))
    orientation = np.where(speed[..., None] > 0, rotated, xquat)
    anchors = position[:, body_id] + _math.rotate(local_anchor, orientation[:, body_id])
    residual = anchors[:, :, 1] - anchors[:, :, 0]
    return LoopDriftResult(error, impulse.reshape(error.shape), pseudo, position, orientation,
                           velocity.copy(), omega.copy(), residual)
