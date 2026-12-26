# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Batched Jacobians, Cartesian forces, sparse inertia and frame transforms."""

import numpy as np

from neuron_sim.primitives.support.static import body_dof_mask, mass_indices, quaternion_dofs
from neuron_sim.primitives.vector_math import reference as math
from neuron_sim.types import Data, Model


def jac(m: Model, d: Data, point, body_id):
    """Return position/rotation Jacobians (nenv, k, nv, 3) for points (nenv, k, 3)."""
    body_id = np.asarray(body_id, dtype=np.int32)
    mask = body_dof_mask(m)[None, body_id, :, None]
    offset = point - d.subtree_com[:, m.body_rootid[body_id]]
    jacp = d.cdof[:, None, :, 3:] + np.cross(d.cdof[:, None, :, :3], offset[:, :, None, :])
    jacr = np.broadcast_to(d.cdof[:, None, :, :3], jacp.shape)
    return jacp * mask, jacr * mask


def jac_dot(m: Model, d: Data, point, body_id):
    """Time derivatives of jac, including quaternion DoF and point-velocity terms."""
    body_id = np.asarray(body_id, dtype=np.int32)
    mask = body_dof_mask(m)[None, body_id, :, None]
    offset = point - d.subtree_com[:, m.body_rootid[body_id]]
    cvel = d.cvel[:, body_id]
    pvel = cvel[..., 3:] + np.cross(cvel[..., :3], offset)
    cdof_dot = np.where(
        quaternion_dofs(m)[None, :, None],
        math.motion_cross(d.cvel[:, m.dof_bodyid], d.cdof),
        d.cdof_dot,
    )
    jacp = (
        cdof_dot[:, None, :, 3:]
        + np.cross(cdof_dot[:, None, :, :3], offset[:, :, None, :])
        + np.cross(d.cdof[:, None, :, :3], pvel[:, :, None, :])
    )
    jacr = np.broadcast_to(cdof_dot[:, None, :, :3], jacp.shape)
    return jacp * mask, jacr * mask


def apply_ft(m: Model, d: Data, force, torque, point, body_id):
    """Sum k Cartesian wrenches into (nenv, nv); also accept a single body/point."""
    if np.ndim(body_id) == 0:
        body_id = np.atleast_1d(body_id)
        force, torque, point = force[:, None, :], torque[:, None, :], point[:, None, :]
    jacp, jacr = jac(m, d, point, body_id)
    return np.einsum("ekvc,ekc->ev", jacp, force) + np.einsum("ekvc,ekc->ev", jacr, torque)


def xfrc_accumulate(m: Model, d: Data):
    """Map external body wrenches at inertial centers to generalized force."""
    return apply_ft(
        m, d, d.xfrc_applied[:, 1:, :3], d.xfrc_applied[:, 1:, 3:], d.xipos[:, 1:], np.arange(1, m.nbody)
    )


def mul_m(m: Model, d: Data, vec):
    """Multiply (nenv, nv) vectors by the symmetric lower-CSR inertia matrix."""
    rows, cols, diag, lower = mass_indices(m)
    out = d.M[:, diag] * vec
    rows, cols = rows[lower], cols[lower]
    np.add.at(out.T, rows, (d.M[:, lower] * vec[:, cols]).T)
    np.add.at(out.T, cols, (d.M[:, lower] * vec[:, rows]).T)
    return out


def full_m(m: Model, d: Data):
    """Expand lower-CSR M into a symmetric (nenv, nv, nv) matrix."""
    rows, cols, _, lower = mass_indices(m)
    mat = np.zeros((d.nenv, m.nv, m.nv), dtype=d.M.dtype)
    mat[:, rows, cols] = d.M
    mat[:, cols[lower], rows[lower]] = d.M[:, lower]
    return mat


def local_to_global(world_pos, world_quat, local_pos, local_quat):
    """Compose broadcastable frames, returning world position and a 3x3 matrix."""
    pos = world_pos + math.rotate(local_pos, world_quat)
    mat = math.quat_to_mat(math.quat_mul(world_quat, local_quat))
    return pos, mat
