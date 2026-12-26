"""Coulomb friction disk projection with a fixed normal impulse."""

import numpy as np


def friction_disk_projection(normal_impulse, friction, trial, valid):
    """Project only the two tangential components, not the full friction cone.

    Nonnegative normal_impulse and friction and the validity mask have shape
    (nenv, nconstraint). The result has the shape and precision of trial,
    (nenv, nconstraint, 2). Invalid slots and zero radii return zero.
    """
    radius = normal_impulse * friction
    active = valid & (radius > 0)
    tangent = np.where(active[..., None], trial, 0)
    length = np.hypot(tangent[..., 0], tangent[..., 1])
    scale = np.divide(radius, length, out=np.ones_like(length), where=active & (length > radius))
    return tangent * scale[..., None]
