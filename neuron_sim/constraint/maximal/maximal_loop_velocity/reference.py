"""Mass-weighted point-velocity projection at a frozen maximal-coordinate pose."""

from typing import NamedTuple

import numpy as np

from neuron_sim.constraint.maximal.maximal_loop_sweep.reference import maximal_loop_sweep
from neuron_sim.primitives.vector_math import reference as _math


class LoopVelocityResult(NamedTuple):
    velocity: np.ndarray
    omega: np.ndarray
    impulse: np.ndarray
    residual: np.ndarray


def run(xpos, xquat, velocity, omega, inv_mass, inv_inertia, body_id, local_anchor,
        iterations, valid=True) -> LoopVelocityResult:
    """Project world COM velocities without advancing or correcting the pose.

    Body vectors are (env, body, 3), unit wxyz maps body to world. Inverse
    masses and body-frame inverse inertias broadcast over env and body;
    both zero prescribe motion. Static body_id (link, 2) selects the ends.
    COM-relative body anchors broadcast to (env, link, 2, 3), valid to
    (env, link). No position bias enters the point velocity difference.

    Sweep the coupled J M^-1 J.T system implicitly in link then xyz order.
    Keep redundant rows in order, starting from zero impulse. Return total
    impulse on end 1 and final point speed difference (1 minus 0), both
    (env, link, 3). Disabled rows return zeros, fixed pairs retain error.
    """
    dtype = xpos.dtype
    fields = (xquat, velocity, omega, inv_mass, inv_inertia, local_anchor)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 arrays')
    nenv, nbody, width = xpos.shape
    if width != 3 or xquat.shape != (nenv, nbody, 4) or velocity.shape != xpos.shape or omega.shape != xpos.shape:
        raise ValueError('expected three-vector body fields and wxyz quaternions')
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    body_id = np.asarray(body_id)
    if body_id.ndim != 2 or body_id.shape[1] != 2 or not np.issubdtype(body_id.dtype, np.integer):
        raise ValueError('expected two integer body indices per link')
    if np.any((body_id < 0) | (body_id >= nbody)) or np.any(body_id[:, 0] == body_id[:, 1]):
        raise ValueError('expected distinct in-range bodies per link')
    nlink = len(body_id)
    inv_mass = np.broadcast_to(inv_mass, (nenv, nbody))
    inv_inertia = np.broadcast_to(inv_inertia, (nenv, nbody, 3, 3))
    local_anchor = np.broadcast_to(local_anchor, (nenv, nlink, 2, 3))
    valid = np.broadcast_to(valid, (nenv, nlink))
    if valid.dtype != np.bool_ or np.any(inv_mass < 0):
        raise ValueError('expected boolean valid and nonnegative inverse masses')

    rotation = _math.quat_to_mat(xquat)
    world = rotation @ inv_inertia @ rotation.swapaxes(-1, -2)
    arms = _math.rotate(local_anchor, xquat[:, body_id])
    axes = np.eye(3, dtype=dtype)[:, None, :] * np.array([-1, 1], dtype=dtype)[:, None]
    jac = np.empty((nenv, nlink, 3, 2, 6), dtype=dtype)
    jac[..., :3] = axes
    jac[..., 3:] = np.cross(arms[:, :, None], axes)
    spatial = np.concatenate((velocity, omega), axis=-1)
    zeros = np.zeros((nenv, 3 * nlink), dtype=dtype)
    impulse, updated, residual = maximal_loop_sweep(
        inv_mass, world, spatial, body_id.repeat(3, axis=0), jac.reshape(nenv, 3 * nlink, 2, 6),
        zeros, zeros, valid.repeat(3, axis=1), iterations,
    )
    shape = (nenv, nlink, 3)
    return LoopVelocityResult(updated[..., :3], updated[..., 3:], impulse.reshape(shape), residual.reshape(shape))
