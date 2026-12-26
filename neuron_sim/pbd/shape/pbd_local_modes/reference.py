"""Mass-weighted material modes with box constraints and shared node projection."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.shape.pbd_shape_matching.reference import _rotation
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class LocalModesStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    rotation: np.ndarray
    coefficient: np.ndarray
    target: np.ndarray
    active: np.ndarray


def _bounded_fit(gram, rhs, lower, upper):
    """Walk to the first blocking bound, releasing bounds with wrong dual sign."""
    count = rhs.shape[-1]
    identity = np.eye(count, dtype=rhs.dtype)
    value = np.clip(np.zeros_like(rhs), lower, upper)
    locked = lower == upper
    for _ in range(4 * (count + 1) ** 2):
        free = ~locked
        matrix = np.where(free[..., :, None] & free[..., None, :], gram, identity)
        fixed = np.where(locked, value, 0)
        residual = rhs - (gram @ fixed[..., None])[..., 0]
        factor, failed = _chol.factor(matrix.reshape(-1, count, count))
        if failed.any():
            raise ArithmeticError('nonpositive free mode pivot')
        trial = _chol.solve(factor, np.where(free, residual, fixed).reshape(-1, count)).reshape(rhs.shape)
        below = trial < lower
        outside = below | (trial > upper)
        bound = np.where(below, lower, upper)
        fraction = np.divide(bound - value, trial - value, out=np.ones_like(rhs), where=outside)
        step = fraction.min(axis=-1, keepdims=True)
        blocked = outside.any(axis=-1, keepdims=True)
        hit = outside & (fraction == step)
        value = np.where(blocked, value + step * (trial - value), trial)
        value = np.clip(np.where(hit, bound, value), lower, upper)
        locked = locked | hit
        gradient = (gram @ value[..., None])[..., 0] - rhs
        violation = np.where(value == lower, -gradient, gradient)
        tolerance = np.finfo(rhs.dtype).eps * count * ((abs(gram) @ abs(value[..., None]))[..., 0] + abs(rhs))
        release = locked & (lower < upper) & ~blocked & (violation > tolerance)
        if not (blocked.any() or release.any()):
            return value
        worst = np.argmax(np.where(release, violation, 0), axis=-1)
        locked &= ~(release & (np.arange(count) == worst[..., None]))
    raise ArithmeticError('bounded mode fit did not converge')


def _center(values, weights):
    first = (weights > 0) & ((weights > 0).cumsum(axis=-1) == 1)
    origin = np.where(first[..., None], values, 0).sum(axis=-2, keepdims=True)
    relative = values - origin
    mean = weights[..., None, :] @ relative
    return origin + mean, relative - mean


def pbd_local_modes(timestep, position, velocity, acceleration, mass, rest_position, membership,
                    modes, limits, member_weight, compliance, fixed, valid, iterations=1) -> LocalModesStep:
    """Fit (C,M,P,3) modes to (E,P,3) particles, then blend goals once per round.

    Reference positions may be (E,P,3) or (E,C,P,3). Shared boolean membership
    and blend weights are (C,P), finite limits (C,M,2). Mass and compliance
    are (E,P). Fixed members fit but never move. Last-round diagnostics are
    zero (identity rotation) for inactive clusters. Empty bases, deficient
    centered modes, invalid material data or pose rank below two do not vote.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dtype = position.dtype
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected (E,P,3) positions')
    environments, particles = position.shape[:2]
    if membership.ndim != 2 or membership.shape[1] != particles or membership.dtype != np.bool_:
        raise ValueError('expected boolean (C,P) membership')
    clusters = membership.shape[0]
    if rest_position.shape == position.shape:
        rest_position = rest_position[:, None]
    elif rest_position.shape != (environments, clusters, particles, 3):
        raise ValueError('expected (E,P,3) or (E,C,P,3) reference')
    if modes.ndim != 4 or modes.shape[0] != clusters or modes.shape[2:] != (particles, 3):
        raise ValueError('expected (C,M,P,3) modes')
    count = modes.shape[1]
    if limits.shape != (clusters, count, 2) or member_weight.shape != membership.shape:
        raise ValueError('expected (C,M,2) limits and (C,P) weights')
    if mass.shape != position.shape[:2] or compliance.shape != mass.shape:
        raise ValueError('expected (E,P) mass and compliance')
    if any(mask.shape != mass.shape or mask.dtype != np.bool_ for mask in (fixed, valid)):
        raise ValueError('expected boolean (E,P) masks')
    if any(array.dtype != dtype for array in (mass, rest_position, modes, limits, member_weight, compliance)):
        raise TypeError('expected matching particle precision')
    if np.any(valid & (~np.isfinite(mass) | (mass <= 0) | ~np.isfinite(compliance) | (compliance < 0))):
        raise ValueError('expected positive mass and nonnegative compliance on valid particles')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, (~fixed).astype(dtype), acceleration, (0, 0, 0), valid)
    projected = prediction.predicted_position.copy()
    inverse = np.divide(1, mass, out=np.zeros_like(mass), where=prediction.dynamic)
    alpha = np.where(prediction.dynamic, compliance, 0) / (dt * dt)
    multiplier = np.zeros_like(position)
    members = valid[:, None] & membership
    blend = np.where(members, member_weight, 0)
    rest = np.where(members[..., None], rest_position, 0)
    basis = np.where(members[:, :, None, :, None], modes, 0)
    lower, upper = limits[..., 0], limits[..., 1]
    good = ((members.sum(axis=-1) >= 3) & np.isfinite(rest).all(axis=(-2, -1))
            & np.isfinite(basis).all(axis=(-3, -2, -1)) & (np.isfinite(blend) & (blend >= 0)).all(axis=-1)
            & np.isfinite(limits).all(axis=(-2, -1)) & (lower <= upper).all(axis=-1) & (count > 0))
    rest[~good] = 0
    basis[~good] = 0
    weights = np.where(members, mass[:, None], 0)
    total = weights.sum(axis=-1, keepdims=True)
    weights /= np.where(total > 0, total, 1)
    _, offsets = _center(rest, weights)
    _, basis = _center(basis, weights[:, :, None])
    design = basis.reshape(environments, clusters, count, particles * 3)
    weighted = (basis * weights[:, :, None, :, None]).reshape(design.shape)
    gram = weighted @ design.swapaxes(-1, -2)
    if count:
        spectrum = np.linalg.eigvalsh(gram)
        good &= spectrum[..., 0] > count * np.finfo(dtype).eps * spectrum[..., -1]
    active = np.zeros_like(good)
    coefficient = np.zeros(design.shape[:-1], dtype)
    target = np.zeros_like(rest)
    rotation = np.broadcast_to(np.eye(3, dtype=dtype), (*good.shape, 3, 3)).copy()
    previous = np.zeros_like(members)
    for _ in range(iterations):
        center, relative = _center(projected[:, None], weights)
        moment = relative.swapaxes(-1, -2) @ (weights[..., None] * offsets)
        scale = abs(moment).max(axis=(-2, -1), keepdims=True)
        moment /= np.where(scale > 0, scale, 1)
        minors = np.cross(moment, np.roll(moment, 1, axis=-2))
        active = good & (abs(minors).max(axis=(-2, -1)) > np.finfo(dtype).eps)
        rotation[:] = np.eye(3, dtype=dtype)
        rotation[active] = _rotation(moment[active], 5)
        local = relative @ rotation - offsets
        rhs = (weighted @ local.reshape(environments, clusters, particles * 3, 1))[..., 0]
        coefficient.fill(0)
        if active.any():
            cluster = np.nonzero(active)[1]
            coefficient[active] = _bounded_fit(gram[active], rhs[active], lower[cluster], upper[cluster])
        shape = offsets + (coefficient[..., None, :] @ design).reshape(rest.shape)
        goals = center + shape @ rotation.swapaxes(-1, -2)
        target = np.where((active[..., None] & members)[..., None], goals, 0)
        votes = active[..., None] & (blend > 0) & prediction.dynamic[:, None]
        weight = np.where(votes, blend, 0)
        denominator = weight.sum(axis=1)[..., None]
        correction = (weight[..., None] * (target - projected[:, None])).sum(axis=1)
        correction /= np.where(denominator > 0, denominator, 1)
        multiplier[np.any(votes != previous, axis=1)] = 0
        previous = votes
        delta = np.divide(correction - alpha[..., None] * multiplier, (inverse + alpha)[..., None],
                          out=np.zeros_like(position), where=denominator > 0)
        multiplier += delta
        np.add(projected, inverse[..., None] * delta, out=projected, where=denominator > 0)
    recovered = pbd_velocity_recovery(dt, position, projected, inverse, valid)
    return LocalModesStep(prediction.predicted_position, projected, recovered, multiplier,
                          rotation, coefficient, target, active)
