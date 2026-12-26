"""Explicit MPM deformation update from spatial shape-function gradients."""

import numpy as np


def mpm_deformation_update(grid_velocity, node_index, weight_gradient, deformation_gradient,
                           dt, particle_valid, neighbor_valid):
    """Return velocity gradient, new deformation gradient, volume ratio, valid, flipped.

    For (env, particle) mask particle_valid, node_index and neighbor_valid
    append a neighbor axis. Each weight_gradient adds a final spatial axis
    (3, in 1/m). Nodes index the local grid_velocity (env, node, 3) in m/s.
    Both gradients returned are (env, particle, 3, 3); all real arrays share
    precision. L[i,j] = sum velocity[i] * weight_gradient[j], without rescaling.

    Only enabled particles with a valid nonzero-gradient slot are valid.
    Other slots need no usable index. Invalid particles get zero L and keep
    their old F. A zero step (scalar or per-environment seconds) also keeps F
    but still reconstructs L. For every returned F, J = det(F), flipped = J < 0.
    """
    dtype = grid_velocity.dtype
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(grid_velocity),))
    active = particle_valid[..., None] & neighbor_valid & np.any(weight_gradient != 0, axis=-1)
    valid = active.any(axis=-1)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= grid_velocity.shape[1]):
        raise IndexError('active node index outside grid')

    velocity_gradient = np.zeros_like(deformation_gradient)
    contribution = grid_velocity[env, node, :, None] * weight_gradient[env, particle, slot, None, :]
    np.add.at(velocity_gradient, (env, particle), contribution)

    updated = deformation_gradient.copy()
    env, particle = np.nonzero(valid & (step[:, None] != 0))
    increment = np.eye(3, dtype=dtype) + step[env, None, None] * velocity_gradient[env, particle]
    updated[env, particle] = increment @ deformation_gradient[env, particle]
    area = np.cross(updated[..., 1, :], updated[..., 2, :])
    ratio = (updated[..., 0, :] * area).sum(axis=-1)
    return velocity_gradient, updated, ratio, valid, ratio < 0
