"""Continuous XPBD twist limits between two mass-fitted material frames."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class RegionTwist(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    angle: np.ndarray
    history_valid: np.ndarray
    gradient: np.ndarray
    multiplier: np.ndarray
    no_response: np.ndarray


def _twist(position, weights, offsets, axis):
    """Return principal twist and its derivative through both proper polar fits."""
    relative = position[:, None] - (weights @ position)[:, :, None]
    moment = relative.swapaxes(-1, -2) @ (weights[..., None] * offsets)
    # A frame whose positions are not finite is fitted as an empty one: no stretch, so it is not
    # fitted, the row gets angle 0 and zero gradient, and the other rows are unaffected.
    bad = ~np.isfinite(moment).all(axis=(-2, -1))
    basis, stretch, right = np.linalg.svd(np.where(bad[..., None, None], 0, moment))
    sign = np.linalg.det(basis @ right) < 0
    basis[sign, :, -1] *= -1
    stretch[sign, -1] *= -1
    rotation = basis @ right
    gaps = np.roll(stretch, 1, axis=-1) + np.roll(stretch, -1, axis=-1)
    eps = np.finfo(position.dtype).eps
    fitted = ((weights > 0).sum(-1) >= 3) & (gaps[..., 0] > 3 * eps * gaps[..., 2])

    directions = (rotation @ axis[:, None, :, None])[..., 0]
    bisector = directions.sum(1)
    denominator = (bisector * bisector).sum(-1) / 2
    regular = fitted.all(-1) & (denominator > 16 * eps)
    spin = bisector / np.where(regular, denominator, 1)[:, None]
    seed = np.eye(3, dtype=position.dtype)[np.argmin(abs(axis), axis=-1)]
    tangent = np.cross(axis, seed)
    rays = (rotation @ tangent[:, None, :, None])[..., 0]
    transported = rays[:, 0] - spin * (rays[:, 0] * bisector).sum(-1, keepdims=True)
    sine = (directions[:, 1] * np.cross(transported, rays[:, 1])).sum(-1)
    cosine = (transported * rays[:, 1]).sum(-1)
    angle = np.arctan2(sine, cosine)
    angle = np.where(angle == -position.dtype.type(np.pi), -angle, angle)

    local = (basis.swapaxes(-1, -2) @ spin[:, None, :, None])[..., 0]
    dual = (basis @ (local / np.where(regular[:, None, None], gaps, 1))[..., None])[..., 0]
    arms = offsets @ rotation.swapaxes(-1, -2)
    blocks = weights[..., None] * np.cross(dual[:, :, None], arms)
    gradient = np.where(regular[:, None, None], blocks[:, 1] - blocks[:, 0], 0)
    return np.where(regular, angle, 0), gradient, regular


def pbd_region_twist(timestep, position, velocity, acceleration, mass, rest_position, membership,
                     fixed, valid, axis, lower, upper, compliance, previous_angle, history_valid,
                     iterations) -> RegionTwist:
    """Limit right relative to left about a shared rest-frame (E,3) axis.

    Membership is (2,P); particle vectors are (E,P,3), masks and mass (E,P).
    Limits in radians, compliance and history are (E,). Pass history_valid=False
    initially or after rebinding, changing axis or teleporting. Otherwise take
    the nearest turn to the previous angle (half-turn ties to even), including
    between iterations. Undefined fits or antipodal axes clear history; fixed
    particles still fit and track twist. Gradient is at the final position.
    A row whose positions are not finite counts as an undefined fit.
    """
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if position.ndim != 3 or position.shape[-1] != 3 or rest_position.shape != position.shape:
        raise ValueError('expected matching (E,P,3) positions')
    count, particles = position.shape[:2]
    if membership.shape != (2, particles) or membership.dtype != np.bool_:
        raise ValueError('expected boolean (2,P) membership')
    if mass.shape != (count, particles) or fixed.shape != mass.shape or fixed.dtype != np.bool_:
        raise ValueError('expected (E,P) mass and boolean fixed mask')
    fields = (lower, upper, compliance, previous_angle)
    if axis.shape != (count, 3) or any(field.shape != (count,) for field in (*fields, history_valid)):
        raise ValueError('expected (E,3) axes and (E,) twist data')
    if history_valid.dtype != np.bool_ or any(field.dtype != dtype for field in (axis, mass, rest_position, *fields)):
        raise TypeError('expected boolean history mask and matching precision')
    prediction = pbd_predict(dt, position, velocity, (~fixed).astype(dtype), acceleration, (0, 0, 0), valid)
    if not np.all(np.isfinite(mass[valid]) & (mass[valid] > 0)):
        raise ValueError('expected finite positive valid masses')
    if not all(np.isfinite(field).all() for field in (lower, upper, compliance, previous_angle[history_valid])):
        raise ValueError('expected finite limits, compliance and valid history')
    if np.any(lower > upper) or np.any(compliance < 0):
        raise ValueError('expected ordered limits and nonnegative compliance')
    length = np.hypot.reduce(axis, axis=-1, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError('expected finite nonzero axes')
    unit = axis / length
    weights = np.where(membership & valid[:, None], mass[:, None], 0)
    total = weights.sum(-1, keepdims=True)
    weights /= np.where(total > 0, total, 1)
    rest = np.where(valid[..., None], rest_position, 0)
    offsets = rest[:, None] - (weights @ rest)[:, :, None]
    projected = prediction.predicted_position.copy()
    inverse = np.divide(1, mass, out=np.zeros_like(mass), where=prediction.dynamic)
    alpha = compliance / (dt * dt)
    multiplier = np.zeros_like(lower)
    for step in range(iterations + 1):
        principal, gradient, regular = _twist(projected, weights, offsets, unit)
        reference = np.where(history_valid & regular, previous_angle, principal)
        angle = principal + 2 * np.pi * np.rint((reference - principal) / (2 * np.pi))
        previous_angle, history_valid = angle, regular
        response = (inverse * (gradient * gradient).sum(-1)).sum(-1)
        mobile = response > 0
        multiplier[~mobile] = 0
        if step == iterations:
            break
        free = angle - response * multiplier
        target = np.clip(free, lower, upper)
        updated = np.divide(target - free, response + alpha, out=np.zeros_like(angle), where=mobile)
        change = updated - multiplier
        multiplier = updated
        move = prediction.dynamic & (change != 0)[:, None]
        delta = (inverse * change[:, None])[..., None] * gradient
        projected[move] += delta[move]
    recovered = pbd_velocity_recovery(dt, position, projected, inverse, valid)
    return RegionTwist(prediction.predicted_position, projected, recovered, angle, regular,
                       gradient, multiplier, ~mobile)
