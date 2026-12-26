"""Batched world-space snapshots of points fixed to rigid bodies."""

from typing import NamedTuple

import numpy as np


class MaterialPoints(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    valid: np.ndarray


def view_material_points(model, data, body_ids, local_offsets, valid=None):
    """Read (environment, request) body IDs and body-frame offsets (..., 3).

    Offsets start at xpos, not xipos. cvel and cacc are world-axis spatial
    vectors (angular first) based at subtree_com[body_rootid]. Supply current
    post-constraint cacc; acceleration retains mj_objectAcceleration's gravity
    convention. Masked or out-of-range requests return zero vectors and False.
    """
    ids = np.asarray(body_ids)
    offsets = np.asarray(local_offsets, dtype=data.dtype)
    if ids.ndim != 2 or ids.shape[0] != data.nenv or offsets.shape != (*ids.shape, 3):
        raise ValueError("expected body_ids (nenv, npoint) and local_offsets (nenv, npoint, 3)")
    if ids.dtype.kind not in "iu":
        raise TypeError("body_ids must be integers")
    keep = (ids >= 0) & (ids < model.nbody)
    if valid is not None:
        mask = np.asarray(valid)
        if mask.shape != ids.shape or mask.dtype != np.bool_:
            raise ValueError("valid must be a boolean array matching body_ids")
        keep &= mask

    env = np.arange(data.nenv)[:, None]
    body = np.where(keep, ids, 0)
    local = np.where(keep[..., None], offsets, 0)
    position = data.xpos[env, body] + np.einsum("...ij,...j->...i", data.xmat[env, body], local)
    arm = position - data.subtree_com[env, model.body_rootid[body]]
    moving = model.body_dofnum[model.body_weldid[body]] != 0
    motion = np.where(moving[..., None], data.cvel[env, body], 0)
    omega = motion[..., :3]
    velocity = motion[..., 3:] + np.cross(omega, arm)
    spatial = data.cacc[env, body]
    acceleration = spatial[..., 3:] + np.cross(spatial[..., :3], arm) + np.cross(omega, velocity)
    return MaterialPoints(*(np.where(keep[..., None], value, 0) for value in (position, velocity, acceleration)), keep)
