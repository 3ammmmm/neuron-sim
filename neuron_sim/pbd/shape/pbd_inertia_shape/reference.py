"""Joint XPBD projection of regional central second moments."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.pbd.shape.pbd_cluster_damping.reference import _centered
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery

_ROW = (0, 1, 2, 0, 0, 1)
_COL = (0, 1, 2, 1, 2, 2)


class InertiaShape(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    center: np.ndarray
    tensor: np.ndarray
    error: np.ndarray
    gradient: np.ndarray
    multiplier: np.ndarray


def _measure(position, weights, total, frame, target):
    center, offset = _centered(position, weights > 0, weights, total)
    fraction = weights / np.where(total > 0, total, 1)
    local = offset @ frame
    weighted = fraction[..., None] * local
    moment = local.swapaxes(-1, -2) @ weighted
    tensor = (moment + moment.swapaxes(-1, -2)) * 0.5
    error = (tensor - target)[..., _ROW, _COL]
    axes = frame.swapaxes(-1, -2)[..., None, :]
    coordinates = weighted.swapaxes(-1, -2)[..., None]
    gradient = axes[:, :, _ROW] * coordinates[:, :, _COL] + axes[:, :, _COL] * coordinates[:, :, _ROW]
    return center, tensor, error, gradient


def _joint_update(gradient, mobility, error, alpha, multiplier):
    shape = (len(error), error.shape[1] * 6)
    jacobian = gradient.reshape(*shape, mobility.shape[1])
    movable = jacobian * mobility[:, None, :]
    active = np.any(movable.reshape(gradient.shape) != 0, axis=(2, 3, 4))[..., None]
    system = movable @ jacobian.swapaxes(1, 2)
    diagonal = np.arange(system.shape[1])
    system[:, diagonal, diagonal] += alpha.reshape(shape)
    rhs = np.where(active, -error - alpha * multiplier, 0).reshape(shape)
    # A row whose positions are not finite solves a zero system: no change and no correction, so its
    # positions stay as they are and the other rows are unaffected.
    bad = ~np.isfinite(system).all(axis=(1, 2)) | ~np.isfinite(rhs).all(axis=1)
    system[bad] = 0
    rhs[bad] = 0
    soft = np.all(alpha > 0, axis=(1, 2))
    change = np.empty_like(rhs)
    if np.any(soft):
        lower, failed = _chol.factor(system[soft])
        soft[soft] = ~failed
        change[soft] = _chol.solve(lower[~failed], rhs[soft])
    if np.any(~soft):
        inverse = np.linalg.pinv(system[~soft], hermitian=True, rtol=None)
        change[~soft] = (inverse @ rhs[~soft, :, None])[..., 0]
    change = np.where(active, change.reshape(error.shape), 0)
    correction = (change.reshape(len(error), 1, shape[1]) @ np.where(bad[:, None, None], 0, movable))[:, 0]
    return change, correction


def pbd_inertia_shape(timestep, position, velocity, acceleration, mass, membership, fixed, valid,
                      frame, target, iterations, compliance=None) -> InertiaShape:
    """Advance (E,P,3) particles with shared boolean (R,P) region membership.

    Mass and masks are (E,P). Columns of frame (E,R,3,3) are material axes
    in world space. Target and returned tensor are mass-normalized central
    second moments in those axes. Error, compliance (default rigid) and
    multiplier use (E,R,6) in xx, yy, zz, xy, xz, yz order, without shear
    scaling. Gradient (E,R,6,P,3) differentiates final error in world space.
    Empty regions have zero diagnostics. Regions without mobile gradients
    do not update multipliers. Singular systems use minimum-norm updates.
    A row whose positions are not finite gets no update; the other rows are
    unaffected.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if mass.shape != position.shape[:2] or fixed.shape != mass.shape or fixed.dtype != np.bool_:
        raise ValueError('expected per-particle mass and boolean fixed mask')
    prediction = pbd_predict(dt, position, velocity, (~fixed).astype(dtype), acceleration, (0, 0, 0), valid)
    if membership.ndim != 2 or membership.shape[1] != mass.shape[1] or membership.dtype != np.bool_:
        raise ValueError('expected boolean (R,P) membership')
    regions = (len(position), len(membership))
    if compliance is None:
        compliance = np.zeros((*regions, 6), dtype=dtype)
    if frame.shape != (*regions, 3, 3) or target.shape != frame.shape or compliance.shape != (*regions, 6):
        raise ValueError('expected (E,R,3,3) frames and targets and (E,R,6) compliance')
    if any(field.dtype != dtype for field in (mass, frame, target, compliance)):
        raise TypeError('all floating arrays must match particle precision')
    if not np.isfinite(mass[valid]).all() or np.any(mass[valid] <= 0):
        raise ValueError('valid particles require finite positive mass')
    weights = np.where(valid[:, None] & membership, mass[:, None], 0)
    total = weights.sum(axis=2, keepdims=True)
    occupied = total > 0
    frame = np.where(occupied[..., None], frame, np.eye(3, dtype=dtype))
    target = np.where(occupied[..., None], target, 0)
    compliance = np.where(occupied, compliance, 0)
    if not all(np.isfinite(field).all() for field in (frame, target, compliance)) or np.any(compliance < 0):
        raise ValueError('expected finite region parameters and nonnegative compliance')
    tolerance = 16 * np.finfo(dtype).eps
    if (np.any(np.abs(frame.swapaxes(-1, -2) @ frame - np.eye(3, dtype=dtype)) > tolerance)
            or np.any(np.linalg.det(frame) <= 0)):
        raise ValueError('expected proper orthonormal material frames')
    if np.any(np.abs(target - target.swapaxes(-1, -2)) > tolerance * (1 + np.abs(target))):
        raise ValueError('expected symmetric targets')

    inv_mass = np.divide(1, mass, out=np.zeros_like(mass), where=prediction.dynamic)
    mobility = np.repeat(inv_mass, 3, axis=1)
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(compliance)
    alpha = compliance / (dt * dt)
    for step in range(iterations + 1):
        center, tensor, error, gradient = _measure(projected, weights, total, frame, target)
        if step == iterations or not len(membership):
            break
        change, correction = _joint_update(gradient, mobility, error, alpha, multiplier)
        multiplier += change
        projected[prediction.dynamic] += correction.reshape(position.shape)[prediction.dynamic]
    speed = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return InertiaShape(prediction.predicted_position, projected, speed, center, tensor, error, gradient, multiplier)
