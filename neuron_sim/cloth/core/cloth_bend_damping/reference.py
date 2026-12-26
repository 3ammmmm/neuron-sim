"""Viscous bending on ordered pairs of cloth triangles."""

from typing import NamedTuple

import numpy as np


class ClothBendDamping(NamedTuple):
    angle_rate: np.ndarray
    moment: np.ndarray
    force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    dissipation: np.ndarray
    valid: np.ndarray


def cloth_bend_damping(position, velocity, hinges, damping=1.0, active=True, fixed=False) -> ClothBendDamping:
    """Evaluate (E,V,3) node states on static (H,4) rows A,B,C,D.

    Positive rotation takes the ABC normal toward BAD about A->B. Rate
    is local even across the angle cut. Moment is -damping * angle_rate;
    dissipation is minus its power. These scalars, nonnegative damping
    and boolean activity have shape (E,H) after broadcasting. Inactive
    rows and faces with origin angle sine <= dtype epsilon give zeros.

    Force (E,H,4,3) follows row order. Node force includes fixed nodes;
    reaction cancels it only where fixed broadcasts true to (E,V).
    Prescribed velocities participate in the rate like all other velocities.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node states (env, vertex, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise TypeError('expected matching float32 or float64 states')
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu':
        raise ValueError('expected integer hinges (hinge, 4)')
    if np.any(hinges < 0) or np.any(hinges >= position.shape[1]):
        raise IndexError('hinge vertex out of bounds')
    shape = (len(position), len(hinges))
    active = np.broadcast_to(active, shape)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if active.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean activity and fixed masks')

    points = np.where(active[..., None, None], position[:, hinges], 0)
    start, end, left, right = np.moveaxis(points, 2, 0)
    edge = end - start
    sides = np.stack((left - start, right - end), axis=2)
    normals = np.cross(np.stack((edge, -edge), axis=2), sides)
    length = np.hypot.reduce(edge, axis=-1)
    area = np.hypot.reduce(normals, axis=-1)
    cutoff = np.finfo(dtype).eps * length[..., None] * np.hypot.reduce(sides, axis=-1)
    valid = active & (area > cutoff).all(axis=-1)
    coeff = np.where(valid, np.broadcast_to(np.asarray(damping, dtype=dtype), shape), 0)
    if not np.all(np.isfinite(coeff) & (coeff >= 0)):
        raise ValueError('damping must be finite and nonnegative')

    length = np.where(valid, length, 1)[..., None]
    area = np.where(valid[..., None], area, 1)
    unit = np.where(valid[..., None, None], normals, 0) / area[..., None]
    tips = -unit * (length / area)[..., None]
    arms = points[:, :, 2:] - start[..., None, :]
    fraction = np.sum(arms * (edge / length)[..., None, :], axis=-1) / length
    grad_end = -np.sum(fraction[..., None] * tips, axis=2)
    grad_start = -grad_end - tips.sum(axis=2)
    gradient = np.concatenate((grad_start[:, :, None], grad_end[:, :, None], tips), axis=2)

    speeds = np.where(valid[..., None, None], velocity[:, hinges], 0)
    relative = speeds[:, :, 1:] - speeds[:, :, :1]
    rate = np.sum(gradient[:, :, 1:] * relative, axis=(2, 3))
    response = (coeff > 0) & (rate != 0)
    moment = np.where(response, -coeff * rate, 0)
    force = np.where(response[..., None, None], moment[..., None, None] * gradient, 0)
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), hinges), force)
    reaction = np.where(fixed[..., None] & (node_force != 0), -node_force, 0)
    dissipation = np.where(response, -moment * rate, 0)
    return ClothBendDamping(rate, moment, force, node_force, reaction, dissipation, valid)
