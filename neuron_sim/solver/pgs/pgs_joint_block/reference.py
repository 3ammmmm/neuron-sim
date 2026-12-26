"""Fixed-round bilateral joint blocks in shared rigid-body velocity space."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


class JointBlockResult(NamedTuple):
    response: np.ndarray
    no_response: np.ndarray
    impulse: np.ndarray
    cvel: np.ndarray
    residual: np.ndarray
    round_delta: np.ndarray


def _factor_blocks(response, active):
    """Factor active principal blocks, stopping failed lanes before division."""
    width = active.shape[-1]
    work = response.copy()
    lower = np.zeros_like(work)
    scale = work.diagonal(axis1=-2, axis2=-1).max(axis=-1, initial=0)
    cutoff = width * np.finfo(work.dtype).eps * scale
    failed = ~active.any(axis=-1)
    for axis in range(width):
        pivot = work[..., axis, axis]
        failed |= active[..., axis] & (pivot <= cutoff)
        live = active[..., axis] & ~failed
        root = np.sqrt(np.where(live, pivot, 1))
        lower[..., axis, axis] = root
        tail = np.where(live[..., None], work[..., axis + 1:, axis], 0) / root[..., None]
        lower[..., axis + 1:, axis] = tail
        work[..., axis + 1:, axis + 1:] -= tail[..., :, None] * tail[..., None, :]
    return lower, failed


def pgs_joint_block(cvel, inv_mass, inv_inertia, body_id, efc_J, target, efc_active, iterations):
    """Sweep joints in slot order, starting with free cvel and zero impulse.

    cvel (E,B,6) stores world angular then COM linear velocity. Inverse
    masses (E,B) and symmetric PSD world inverse inertias (E,B,3,3) may
    both be zero for prescribed motion. body_id (E,J,2) indexes distinct
    endpoints. Signed efc_J (E,J,R,2,6) includes moment arms. Target speed
    and boolean active mask are (E,J,R); floats share float32 or float64.

    response (E,J,R,R) is J M^-1 J.T with disabled rows/columns zero.
    Empty blocks or any active Schur pivot <= R eps max(diag(response))
    set no_response (E,J) and skip the entire block, without damping or
    pseudoinversion. Skipped and disabled rows have zero impulse, exit
    residual (J cvel - target) and round_delta (E,iterations,J,R).
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    nenv, njoint, width = target.shape
    env = np.arange(nenv)[:, None, None]
    jac = np.where(efc_active[..., None, None], efc_J, 0)
    unit = np.empty_like(jac)
    unit[..., :3] = np.einsum('ejbik,ejrbk->ejrbi', inv_inertia[env, body_id], jac[..., :3])
    unit[..., 3:] = inv_mass[env, body_id][:, :, None, :, None] * jac[..., 3:]
    response = np.einsum('ejrbi,ejsbi->ejrs', jac, unit)
    lower, failed = _factor_blocks(response, efc_active)
    live = efc_active & ~failed[..., None]
    target = np.where(live, target, 0)
    velocity = cvel.copy()
    impulse = np.zeros_like(target)
    history = np.empty((nenv, iterations, njoint, width), dtype=cvel.dtype)
    for step in range(iterations):
        for joint in range(njoint):
            pair = body_id[:, joint]
            speed = np.einsum('erbi,ebi->er', jac[:, joint], velocity[env[:, 0], pair])
            rhs = np.where(live[:, joint], target[:, joint] - speed, 0)
            delta = _chol.solve(lower[:, joint], rhs)
            history[:, step, joint] = delta
            impulse[:, joint] += delta
            velocity[env[:, 0], pair] += np.einsum('er,erbi->ebi', delta, unit[:, joint])

    residual = np.einsum('ejrbi,ejbi->ejr', jac, velocity[env, body_id]) - target
    return JointBlockResult(response, failed, impulse, velocity, np.where(live, residual, 0), history)
