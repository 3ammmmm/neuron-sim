"""Mass-weighted PBD shape matching with simultaneous cluster projections."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import quat_to_mat
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class ShapeMatchingStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def _rotation(covariance, sweeps):
    """Maximize trace(R.T @ covariance) by cyclic Jacobi on the quaternion form."""
    trace = np.trace(covariance, axis1=-2, axis2=-1)
    skew = covariance - covariance.swapaxes(-1, -2)
    identity = np.eye(4, dtype=covariance.dtype)
    form = -trace[..., None, None] * identity
    form[..., 0, 0] = trace
    form[..., 0, 1:] = form[..., 1:, 0] = skew[..., [2, 0, 1], [1, 2, 0]]
    form[..., 1:, 1:] += covariance + covariance.swapaxes(-1, -2)
    basis = np.broadcast_to(identity, form.shape).copy()
    resolution = np.finfo(covariance.dtype).eps ** 2 * np.max(np.abs(form), axis=(-2, -1), keepdims=True)
    for _ in range(sweeps):
        for left, right in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
            form = np.where(np.abs(form) > resolution, form, 0)
            gap = form[..., right, right] - form[..., left, left]
            cross = 2 * form[..., left, right]
            divisor = gap + np.copysign(np.hypot(gap, cross), gap)
            tangent = np.divide(cross, divisor, out=np.zeros_like(gap), where=divisor != 0)
            cosine = 1 / np.hypot(1, tangent)
            plane = np.broadcast_to(identity, form.shape).copy()
            plane[..., left, left] = plane[..., right, right] = cosine
            plane[..., left, right] = tangent * cosine
            plane[..., right, left] = -plane[..., left, right]
            form = plane.swapaxes(-1, -2) @ form @ plane
            form[..., left, right] = form[..., right, left] = 0
            basis = basis @ plane
    best = np.argmax(form.diagonal(axis1=-2, axis2=-1), axis=-1)
    quat = np.take_along_axis(basis, best[..., None, None], axis=-1)[..., 0]
    return quat_to_mat(quat / np.linalg.norm(quat, axis=-1, keepdims=True))


def pbd_shape_matching(timestep, position, velocity, acceleration, mass, rest_position,
                       membership, fixed, valid, iterations, rotation_sweeps=5) -> ShapeMatchingStep:
    """Advance (E,P,3) vectors using shared boolean (C,P) membership.

    Positive (E,P) masses include fixed anchors in the fit. Fixed nodes never
    move; invalid nodes are excluded and output zero. Acceleration is already
    mass-scaled. Each round averages corrections from incident solvable clusters.
    Empty clusters and covariance of numerical rank below two contribute nothing;
    planar fits are allowed. Ties use the first maximal Jacobi diagonal.
    """
    for count, minimum in ((iterations, 0), (rotation_sweeps, 1)):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < minimum:
            raise ValueError('expected nonnegative iterations and positive rotation_sweeps')
    if position.ndim != 3 or position.shape[-1] != 3 or rest_position.shape != position.shape:
        raise ValueError('expected matching (E,P,3) positions')
    if mass.dtype != position.dtype or rest_position.dtype != position.dtype:
        raise TypeError('mass and rest_position must match particle precision')
    if membership.ndim != 2 or membership.shape[1] != position.shape[1] or membership.dtype != np.bool_:
        raise ValueError('expected boolean (C,P) membership')
    if mass.shape != position.shape[:2] or any(mask.shape != mass.shape or mask.dtype != np.bool_
                                               for mask in (fixed, valid)):
        raise ValueError('expected (E,P) mass and boolean masks')
    if np.any(valid & (~np.isfinite(mass) | (mass <= 0))):
        raise ValueError('valid particles require finite positive mass')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')

    mobility = (~fixed).astype(position.dtype)
    prediction = pbd_predict(dt, position, velocity, mobility, acceleration, (0, 0, 0), valid)
    projected = prediction.predicted_position.copy()
    members = membership[None] & valid[:, None, :]
    weights = np.where(members, mass[:, None, :], 0)
    total = weights.sum(axis=-1, keepdims=True)
    weights /= np.where(total > 0, total, 1)
    rest = np.where(valid[..., None], rest_position, 0)
    offsets = rest[:, None] - (weights @ rest)[:, :, None]
    weighted = weights[..., None] * offsets
    for _ in range(iterations):
        center = weights @ projected
        relative = projected[:, None] - center[:, :, None]
        covariance = relative.swapaxes(-1, -2) @ weighted
        scale = np.max(np.abs(covariance), axis=(-2, -1), keepdims=True)
        scaled = covariance / np.where(scale > 0, scale, 1)
        minors = np.cross(scaled, np.roll(scaled, 1, axis=-2))
        rank_two = np.max(np.abs(minors), axis=(-2, -1)) > np.finfo(position.dtype).eps
        solvable = (members.sum(axis=-1) >= 3) & rank_two
        rotation = _rotation(scaled, rotation_sweeps)
        correction = offsets @ rotation.swapaxes(-1, -2) - relative
        active = members & solvable[..., None] & prediction.dynamic[:, None, :]
        summed = np.where(active[..., None], correction, 0).sum(axis=1)
        counts = active.sum(axis=1, dtype=position.dtype)
        projected += summed / np.maximum(counts[..., None], 1)
    velocity = pbd_velocity_recovery(dt, position, projected, mobility, valid)
    return ShapeMatchingStep(prediction.predicted_position, projected, velocity)
