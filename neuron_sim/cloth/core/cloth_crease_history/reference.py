"""Rate-independent plastic cloth hinges with angular damping."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.cloth_hinge_bending.reference import _principal


class ClothCreaseHistory(NamedTuple):
    angle: np.ndarray
    angular_velocity: np.ndarray
    rest_angle: np.ndarray
    plastic_increment: np.ndarray
    elastic_angle: np.ndarray
    energy: np.ndarray
    dissipation: np.ndarray
    force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


def _geometry(points):
    start, end, left, right = np.moveaxis(points, 2, 0)
    edge = end - start
    length = np.linalg.norm(edge, axis=-1)
    sides = np.stack((left - start, right - end), axis=2)
    normals = np.cross(np.stack((edge, -edge), axis=2), sides)
    area = np.linalg.norm(normals, axis=-1)
    cutoff = np.finfo(points.dtype).eps * length[..., None] * np.linalg.norm(sides, axis=-1)
    valid = (length > 0) & (area > cutoff).all(axis=-1)
    length = np.where(valid, length, 1)
    axis = edge / length[..., None]
    area = np.where(valid[..., None], area, 1)
    unit = np.where(valid[..., None, None], normals, 0) / area[..., None]
    first, second = np.moveaxis(unit, 2, 0)
    sine = (axis * np.cross(first, second)).sum(axis=-1)
    cosine = (first * second).sum(axis=-1)
    angle = _principal(np.arctan2(sine, np.where(valid, cosine, 1)))

    tips = -unit * (length[..., None] / area)[..., None]
    fraction = (sides * axis[..., None, :]).sum(axis=-1) / length[..., None]
    fraction[..., 1] += 1
    grad_end = -(fraction[..., None] * tips).sum(axis=2)
    grad_start = -tips.sum(axis=2) - grad_end
    gradient = np.concatenate((grad_start[:, :, None], grad_end[:, :, None], tips), axis=2)
    return angle, gradient, valid


def cloth_crease_history(position, velocity, hinges, rest_angle, yield_min, yield_max,
                         stiffness=1.0, damping=0.0, fixed=False, active=True) -> ClothCreaseHistory:
    """Advance one perfect-plastic return map on (E,V,3) float32/64 states.

    Each (H,4) row A,B,C,D measures ABC to BAD about AB in (-pi,pi].
    Broadcast history, material and active to (E,H). Clip the wrapped trial
    angle minus rest to [yield_min, yield_max] containing zero (radians).
    Transfer only the excess to rest_angle; feed this output into the next
    call. Inactive and degenerate rows retain history and give zero response.

    Force (E,H,4,3) uses the updated rest held fixed and the full geometric
    angle rate. Dissipation is viscous power loss, excluding plastic work.
    Prescribed nodes use their supplied velocities; reaction cancels the
    assembled node_force where fixed broadcasts true to (E,V).
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node vectors (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise TypeError('expected matching float32 or float64 states')
    hinges = np.asarray(hinges)
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu':
        raise ValueError('expected integer hinges (hinge, 4)')
    if np.any(hinges < 0) or np.any(hinges >= position.shape[1]):
        raise IndexError('hinge vertex out of bounds')
    shape = (len(position), len(hinges))
    active = np.broadcast_to(active, shape)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if active.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean active and fixed masks')

    points = np.where(active[..., None, None], position[:, hinges], 0)
    angle, gradient, valid = _geometry(points)

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    history = field(rest_angle)
    rest, lower, upper, spring, drag = (
        np.where(valid, field(value), 0) for value in (history, yield_min, yield_max, stiffness, damping)
    )
    if not all(np.isfinite(value).all() for value in (rest, lower, upper, spring, drag)):
        raise ValueError('expected finite crease data')
    if np.any((lower > 0) | (upper < 0) | (spring < 0) | (drag < 0)):
        raise ValueError('yield interval must contain zero and coefficients must be nonnegative')

    trial = _principal(angle - rest)
    elastic = np.clip(trial, lower, upper)
    increment = trial - elastic
    updated = np.where(increment != 0, _principal(rest + increment), history)
    speeds = np.where(valid[..., None, None], velocity[:, hinges], 0)
    rate = (gradient * speeds).sum(axis=(-2, -1))
    moment = spring * elastic + drag * rate
    force = -moment[..., None, None] * gradient
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), hinges), force)
    reaction = np.where(fixed[..., None], -node_force, 0)
    return ClothCreaseHistory(angle, rate, updated, increment, elastic, 0.5 * spring * elastic**2,
                              drag * rate**2, force, node_force, reaction, valid)
