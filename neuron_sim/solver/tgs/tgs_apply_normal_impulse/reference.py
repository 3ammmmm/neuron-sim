"""Apply one TGS normal impulse change to a pair of rigid bodies."""

import numpy as np


def tgs_apply_normal_impulse(linear, angular, inv_mass, inv_inertia, arm, normal, delta_impulse, valid):
    """Return updated world linear and angular velocities per (environment, contact).

    Each slot has (2, 3) velocities and COM-to-contact arms, (2,) inverse
    masses and (2, 3, 3) world inverse inertias. The unit normal points from
    side 0 to side 1. Supply the signed change, not the accumulated impulse.
    A static side has zero inverse mass and zero inverse inertia.
    """
    active = valid & (delta_impulse != 0)
    impulse = np.zeros_like(normal)
    np.multiply(normal, delta_impulse[..., None], out=impulse, where=active[..., None])
    pair = np.stack((-impulse, impulse), axis=-2)
    mobile = (inv_mass != 0) | np.any(inv_inertia != 0, axis=(-2, -1))
    update = active[..., None] & mobile
    next_linear = linear.copy()
    next_angular = angular.copy()
    next_linear[update] += inv_mass[update, None] * pair[update]
    torque = np.cross(arm[update], pair[update])
    next_angular[update] += np.einsum("nij,nj->ni", inv_inertia[update], torque)
    return next_linear, next_angular
