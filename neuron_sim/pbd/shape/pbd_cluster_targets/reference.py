"""Weighted rigid fits and compliant tracking of cluster material points."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import quat_to_mat
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class ClusterTargets(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    translation: np.ndarray
    rotation: np.ndarray
    free_rotation: np.ndarray
    fitted_target: np.ndarray
    multiplier: np.ndarray
    reaction_force: np.ndarray
    active: np.ndarray
    bad_target: np.ndarray
    no_response: np.ndarray


def _swing(source, destination):
    """Shortest arc, with a deterministic perpendicular for opposite axes."""
    cross = np.cross(source, destination)
    sine = np.linalg.norm(cross, axis=-1, keepdims=True)
    cosine = (source * destination).sum(axis=-1, keepdims=True)
    basis = np.eye(3, dtype=source.dtype)[np.argmin(abs(source), axis=-1)]
    axis = np.where(sine > 0, cross, np.cross(source, basis))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    half = np.arctan2(sine, cosine) / 2
    return quat_to_mat(np.concatenate((np.cos(half), np.sin(half) * axis), axis=-1))


def _fit(points, targets, weights):
    scale = weights.max(axis=-1, keepdims=True, initial=0)
    relative = weights / np.where(scale > 0, scale, 1)
    fractions = relative / np.maximum(relative.sum(axis=-1, keepdims=True), 1)

    first = (weights > 0) & ((weights > 0).cumsum(axis=-1) == 1)

    def center(values):
        origin = np.where(first[..., None], values, 0).sum(axis=-2, keepdims=True)
        offsets = values - origin
        mean = fractions[..., None, :] @ offsets
        return (origin + mean)[..., 0, :], offsets - mean

    source, local = center(points)
    destination, world = center(targets)
    covariance = world.swapaxes(-1, -2) @ (fractions[..., None] * local)
    # A cluster whose points are not finite is fitted as a point fit (identity rotation); its
    # translation and fitted targets keep the non-finite value of its own row only.
    bad = ~np.isfinite(covariance).all(axis=(-2, -1))
    left, singular, right = np.linalg.svd(np.where(bad[..., None, None], 0, covariance))
    identity = np.eye(3, dtype=points.dtype)
    reflected = np.linalg.det(left @ right) < 0
    left[..., :, 2] *= np.where(reflected, -1, 1)[..., None]
    rotation = left @ right
    line = singular[..., 1] <= 3 * np.finfo(points.dtype).eps * singular[..., 0]
    point = singular[..., 0] == 0
    axis = left[..., :, 0]
    rotation[line] = _swing(right[line, 0, :], axis[line])
    rotation[point] = identity
    free = np.where(line[..., None, None], axis[..., :, None] * axis[..., None, :], 0)
    free[point] = identity
    translation = destination - (rotation @ source[..., None])[..., 0]
    fitted = local @ rotation.swapaxes(-1, -2) + destination[..., None, :]
    return translation, rotation, free, np.where(weights[..., None] > 0, fitted, 0)


def pbd_cluster_targets(timestep, position, velocity, acceleration, mass, membership, barycentric,
                        target, weights, compliance, fixed, valid, target_valid, iterations) -> ClusterTargets:
    """Fit predicted material points once, then sweep their XPBD constraints.

    Particle vectors (E,P,3) include mass-scaled acceleration. Positive mass,
    fixed and valid are (E,P). Membership (E,C,P) selects cluster members.
    Each (E,C,T,P) barycentric row must sum to one on valid members; missing
    support disables the row. Targets (E,C,T,3) have scalar weights, compliance
    and target_valid (E,C,T). Zero weight releases a row. Bad enabled rows are
    flagged and ignored. Fixed supports participate in fitting, not motion.

    Rotation maps predicted to world coordinates before translation. The
    free_rotation matrix projects onto unconstrained world rotation axes:
    identity for point/empty fits, axial for lines, zero for full fits.
    Empty fits have identity pose. Only material supports receive corrections;
    no off-axis constraint is inferred. Reaction is force on each fitted
    target, opposite to its constraint force. Multipliers reset per call.
    A cluster whose predicted points are not finite gets the point-fit pose;
    the other rows are unaffected.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if mass.shape != position.shape[:2] or fixed.shape != mass.shape or fixed.dtype != np.bool_:
        raise ValueError('expected (E,P) mass and boolean fixed mask')
    prediction = pbd_predict(dt, position, velocity, (~fixed).astype(dtype), acceleration, (0, 0, 0), valid)
    if membership.ndim != 3 or membership.shape[::2] != mass.shape or membership.dtype != np.bool_:
        raise ValueError('expected boolean (E,C,P) membership')
    if weights.ndim != 3 or weights.shape[:2] != membership.shape[:2] or compliance.shape != weights.shape:
        raise ValueError('expected (E,C,T) weights and compliance')
    if target_valid.shape != weights.shape or target_valid.dtype != np.bool_:
        raise ValueError('expected boolean (E,C,T) target validity')
    if target.shape != (*weights.shape, 3) or barycentric.shape != (*weights.shape, mass.shape[1]):
        raise ValueError('expected (E,C,T,3) target and (E,C,T,P) barycentric coordinates')
    if any(array.dtype != dtype for array in (mass, barycentric, target, weights, compliance)):
        raise TypeError('expected matching particle precision')
    if np.any(valid & (~np.isfinite(mass) | (mass <= 0))):
        raise ValueError('valid particles require finite positive mass')

    members = membership & valid[:, None, :]
    supported = ((barycentric == 0) | members[:, :, None, :]).all(axis=-1)
    bounded = np.isfinite(barycentric) & (barycentric >= 0) & (barycentric <= 1)
    total = np.where(bounded, barycentric, 0).sum(axis=-1)
    good = (np.isfinite(weights) & (weights > 0) & np.isfinite(target).all(axis=-1)
            & np.isfinite(compliance) & (compliance >= 0) & bounded.all(axis=-1)
            & (abs(total - 1) <= mass.shape[1] * np.finfo(dtype).eps))
    enabled = target_valid & (weights != 0)
    active = enabled & good & supported
    gradient = np.where(active[..., None], barycentric, 0)
    predicted = prediction.predicted_position
    points = gradient @ predicted[:, None]
    translation, rotation, free, fitted = _fit(points, np.where(active[..., None], target, 0),
                                              np.where(active, weights, 0))
    inverse = np.divide(1, mass, out=np.zeros_like(mass), where=prediction.dynamic)
    mobility = gradient * inverse[:, None, None, :]
    response = (gradient * mobility).sum(axis=-1)
    solve = response > 0
    alpha = np.zeros_like(weights)
    alpha[solve] = compliance[solve] / (dt * dt * weights[solve])
    projected = predicted.copy()
    multiplier = np.zeros_like(target)
    for _ in range(iterations):
        for cluster, row in np.ndindex(weights.shape[1:]):
            env = np.flatnonzero(solve[:, cluster, row])
            index = (env, cluster, row)
            anchor = (gradient[index][..., None] * projected[env]).sum(axis=1)
            softness = alpha[index][:, None]
            residual = fitted[index] - anchor - softness * multiplier[index]
            change = residual / (response[index][:, None] + softness)
            multiplier[index] += change
            gain = mobility[index]
            batch, node = np.nonzero(gain)
            projected[env[batch], node] += gain[batch, node, None] * change[batch]
    recovered = pbd_velocity_recovery(dt, position, projected, inverse, valid)
    reaction = np.where(solve[..., None], -multiplier / (dt * dt), 0)
    return ClusterTargets(predicted, projected, recovered, translation, rotation, free, fitted,
                          multiplier, reaction, active, enabled & ~good, ~solve)
