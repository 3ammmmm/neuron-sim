"""Compliant anchor and direction matching between two fitted particle clusters."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.shape.pbd_shape_matching.reference import _rotation
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class ClusterJoint(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    anchor: np.ndarray
    direction: np.ndarray
    constraint: np.ndarray
    multiplier: np.ndarray
    no_response: np.ndarray


def _skew(vector):
    return np.cross(vector[..., None, :], np.eye(3, dtype=vector.dtype)).swapaxes(-1, -2)


def _linearize(position, weights, offsets, local_anchor, reference_direction):
    """Differentiate the proper polar fit, including its dependence on every node."""
    center = weights @ position
    relative = position[:, None] - center[:, :, None]
    covariance = relative.swapaxes(-1, -2) @ (weights[..., None] * offsets)
    scale = np.max(abs(covariance), axis=(-2, -1), keepdims=True)
    rotation = _rotation(covariance / np.where(scale > 0, scale, 1), 5)
    stretch = covariance @ rotation.swapaxes(-1, -2)
    stretch = (stretch + stretch.swapaxes(-1, -2)) / 2
    identity = np.eye(3, dtype=position.dtype)
    inertia = np.trace(stretch, axis1=-2, axis2=-1)[..., None, None] * identity - stretch
    # A cluster whose positions are not finite is not fitted, so its pair skips the projection and the
    # other rows are unaffected.
    inertia = np.where(np.isfinite(inertia).all(axis=(-2, -1))[..., None, None], inertia, 0)
    gaps = np.linalg.eigvalsh(inertia)
    fitted = ((weights > 0).sum(-1) >= 3) & (gaps[..., 0] > 3 * np.finfo(position.dtype).eps * gaps[..., -1])
    inverse = np.linalg.inv(np.where(fitted[..., None, None], inertia, identity))
    arms = offsets @ rotation.swapaxes(-1, -2)
    angular = inverse[:, :, None] @ _skew(arms)
    lever = (rotation @ local_anchor[..., None])[..., 0]
    direction = (rotation @ reference_direction[..., None])[..., 0]
    anchor = center + lever
    translation = identity - _skew(lever)[:, :, None] @ angular
    alignment = -_skew(direction)[:, :, None] @ angular
    blocks = weights[..., None, None] * np.concatenate((translation, alignment), axis=-2)
    gradient = (blocks[:, 0] - blocks[:, 1]).swapaxes(1, 2)
    constraint = np.concatenate((anchor[:, 0] - anchor[:, 1], direction[:, 0] - direction[:, 1]), axis=-1)
    return anchor, direction, constraint, gradient, fitted


def pbd_cluster_joint(timestep, position, velocity, acceleration, mass, rest_position, membership,
                      fixed, valid, local_anchor, reference_direction, compliance, iterations) -> ClusterJoint:
    """Project one joint per environment on (E,P,3) particles with (2,P) membership.

    Mass, fixed and valid are (E,P). Both (E,2,3) local vectors use the rest
    frame, anchors relative to mass centers and directions normalized here.
    Compliance (E,2) controls anchor coincidence and axis alignment (free twist).
    Six world rows use left minus right, with multipliers reset each step.
    Final geometry is zero for an indeterminate fit. Such a pair or a pair
    with zero mobile response skips projection; fixed nodes still affect fits.
    A cluster whose predicted positions are not finite counts as indeterminate.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if position.ndim != 3 or position.shape[-1] != 3 or rest_position.shape != position.shape:
        raise ValueError('expected matching (E,P,3) positions')
    if mass.shape != position.shape[:2] or fixed.shape != mass.shape or valid.shape != mass.shape:
        raise ValueError('expected (E,P) masses and masks')
    if membership.shape != (2, position.shape[1]) or any(mask.dtype != np.bool_ for mask in (membership, fixed, valid)):
        raise ValueError('expected boolean (2,P) membership and boolean particle masks')
    if compliance.shape != (len(position), 2) or any(
            vector.shape != (len(position), 2, 3) for vector in (local_anchor, reference_direction)):
        raise ValueError('expected (E,2) compliance and (E,2,3) local vectors')
    if any(array.dtype != dtype for array in (mass, rest_position, local_anchor, reference_direction, compliance)):
        raise TypeError('expected matching particle and joint precision')
    if np.any(valid & (~np.isfinite(mass) | (mass <= 0))) or not np.all(np.isfinite(compliance) & (compliance >= 0)):
        raise ValueError('expected positive valid masses and nonnegative finite compliance')
    length = np.hypot.reduce(reference_direction, axis=-1, keepdims=True)
    if not np.all(np.isfinite(local_anchor)) or not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError('expected finite anchors and finite nonzero directions')

    mobile = valid & ~fixed
    prediction = pbd_predict(dt, position, velocity, mobile.astype(dtype), acceleration, (0, 0, 0), valid)
    projected = prediction.predicted_position.copy()
    inv_mass = np.divide(1, mass, out=np.zeros_like(mass), where=mobile)
    weights = np.where(membership & valid[:, None], mass[:, None], 0)
    total = weights.sum(-1, keepdims=True)
    weights /= np.where(total > 0, total, 1)
    rest = np.where(valid[..., None], rest_position, 0)
    offsets = rest[:, None] - (weights @ rest)[:, :, None]
    unit = reference_direction / length
    alpha = np.repeat(compliance / (dt * dt), 3, axis=1)
    multiplier = np.zeros_like(alpha)
    for step in range(iterations + 1):
        anchor, direction, constraint, gradient, fitted = _linearize(projected, weights, offsets, local_anchor, unit)
        weighted = gradient * inv_mass[:, None, :, None]
        shape = (len(position), 6, 3 * position.shape[1])
        response = weighted.reshape(shape) @ gradient.reshape(shape).swapaxes(1, 2)
        active = fitted.all(axis=1) & np.any(response != 0, axis=(1, 2))
        if step == iterations:
            break
        system = response[active] + alpha[active, :, None] * np.eye(6, dtype=dtype)
        residual = constraint[active] + alpha[active] * multiplier[active]
        regular = (alpha[active] > 0).all(axis=1)
        change = np.empty_like(residual)
        change[regular] = np.linalg.solve(system[regular], -residual[regular, :, None])[..., 0]
        inverse = np.linalg.pinv(system[~regular], rcond=6 * np.finfo(dtype).eps, hermitian=True)
        change[~regular] = -(inverse @ residual[~regular, :, None])[..., 0]
        multiplier[active] += change
        correction = np.zeros_like(projected)
        correction[active] = np.einsum('er,erpc->epc', change, weighted[active])
        update = mobile & active[:, None]
        projected[update] += correction[update]
    velocity = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    anchor[~fitted] = direction[~fitted] = 0
    constraint[~fitted.all(axis=1)] = 0
    return ClusterJoint(prediction.predicted_position, projected, velocity, anchor, direction,
                        constraint, multiplier, ~active)
