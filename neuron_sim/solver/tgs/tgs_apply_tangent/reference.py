"""Apply a signed two-axis TGS impulse increment at a contact."""

import numpy as np


def tgs_apply_tangent(linear, angular, inv_mass, inv_inertia, arm, tangent, delta_impulse, valid):
    """Return updated world velocities and side-1 minus side-0 tangent speed.

    Per (environment, slot), velocities and COM-to-point arms are (2, 3),
    inverse masses (2,) and world inverse inertias (2, 3, 3). The two
    orthonormal tangent rows map the (2,) actual increment to side 1.
    Invalid slots retain both states and return zero speed. Fixed sides
    have zero inverse mass and inertia but retain their prescribed motion.
    """
    next_linear = linear.copy()
    next_angular = angular.copy()
    active = valid & np.any(delta_impulse != 0, axis=-1)
    impulse = np.einsum("ni,nij->nj", delta_impulse[active], tangent[active])
    pair = np.stack((-impulse, impulse), axis=1)
    next_linear[active] += inv_mass[active, :, None] * pair
    torque = np.cross(arm[active], pair)
    next_angular[active] += np.einsum("nsij,nsj->nsi", inv_inertia[active], torque)

    point = next_linear[valid] + np.cross(next_angular[valid], arm[valid])
    speed = np.zeros((*valid.shape, 2), dtype=linear.dtype)
    speed[valid] = np.einsum("nij,nj->ni", tangent[valid], point[:, 1] - point[:, 0])
    return next_linear, next_angular, speed
