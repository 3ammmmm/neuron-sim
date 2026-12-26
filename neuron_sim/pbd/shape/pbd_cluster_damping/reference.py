"""Mass-orthogonal rigid velocity projection for PBD clusters."""

from typing import NamedTuple

import numpy as np


class ClusterDamping(NamedTuple):
    center: np.ndarray
    center_velocity: np.ndarray
    angular_momentum: np.ndarray
    angular_velocity: np.ndarray
    reaction_impulse: np.ndarray
    velocity: np.ndarray


def _centered(values, members, weights, total):
    """Use a local origin so identical member values have exactly zero offset."""
    origin = np.min(np.where(members[..., None], values[:, None], np.inf), axis=2, initial=np.inf)
    origin = np.where(total > 0, origin, 0)
    local = np.where(members[..., None], values[:, None] - origin[:, :, None], 0)
    mean = (weights[..., None] * local).sum(axis=2) / np.where(total > 0, total, 1)
    return origin + mean, np.where(members[..., None], local - mean[:, :, None], 0)


def pbd_cluster_damping(position, velocity, mass, membership, fixed, valid, damping) -> ClusterDamping:
    """Remove a scalar fraction [0,1] of nonrigid velocity from a snapshot.

    Vectors are (E,P,3), masses and masks (E,P), shared membership (C,P).
    First four outputs are (E,C,3), about the mass center before damping.
    The minimum-norm spin ignores unobservable axes. Empty fits return zero,
    and so does the spin of a cluster whose positions are not finite.
    Fixed members fit at rest; reaction_impulse is the impulse transferred to
    each support (E,P,3). Invalid particles are excluded and return zero.

    Divide each cluster's correction by its largest member incidence count
    (ignoring singletons), then sum. This preserves each impulse and torque
    balance while keeping the total damping weight at each node <= 1.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype or mass.dtype != dtype:
        raise TypeError('expected matching float32 or float64 inputs')
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (E,P,3) vectors')
    if mass.shape != position.shape[:2] or any(mask.shape != mass.shape or mask.dtype != np.bool_
                                               for mask in (fixed, valid)):
        raise ValueError('expected (E,P) mass and boolean masks')
    if membership.ndim != 2 or membership.shape[1] != mass.shape[1] or membership.dtype != np.bool_:
        raise ValueError('expected boolean (C,P) membership')
    if np.any(valid & (~np.isfinite(mass) | (mass <= 0))):
        raise ValueError('valid nodes require finite positive mass')
    if np.ndim(damping) or not 0 <= damping <= 1:
        raise ValueError('expected scalar damping in [0,1]')

    moving = valid & ~fixed
    speed = np.where(moving[..., None], velocity, 0)
    members = membership[None] & valid[:, None]
    weights = np.where(members, mass[:, None], 0)
    total = weights.sum(axis=2, keepdims=True)
    center, radius = _centered(np.where(valid[..., None], position, 0), members, weights, total)
    center_velocity, relative = _centered(speed, members, weights, total)
    weighted = weights[..., None] * radius
    momentum = np.cross(weighted, relative).sum(axis=2)
    moment = radius.swapaxes(-1, -2) @ weighted
    trace = np.trace(moment, axis1=-2, axis2=-1)
    inertia = trace[..., None, None] * np.eye(3, dtype=dtype) - moment
    # A cluster whose positions are not finite has no observable spin; the other rows are unaffected.
    bad = ~np.isfinite(inertia).all(axis=(-2, -1))
    inverse = np.linalg.pinv(np.where(bad[..., None, None], 0, inertia), hermitian=True, rtol=None)
    spin = np.where(bad[..., None], 0, (inverse @ momentum[..., None])[..., 0])

    active = members & (members.sum(axis=2, keepdims=True) > 1)
    degree = active.sum(axis=1, dtype=dtype)
    divisor = np.max(np.where(active, degree[:, None], 0), axis=2, initial=1)
    internal = relative - np.cross(spin[:, :, None], radius)
    change = -((dtype.type(damping) / divisor)[..., None, None] * internal).sum(axis=1)
    reaction = np.where(valid & fixed, mass, 0)[..., None] * change
    corrected = np.where(moving[..., None] & (change != 0), speed + change, speed)
    return ClusterDamping(center, center_velocity, momentum, spin, reaction, corrected)
