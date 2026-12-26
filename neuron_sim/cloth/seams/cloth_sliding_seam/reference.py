"""Cloth stitches sliding along a piecewise linear material rail."""

from typing import NamedTuple

import numpy as np


class ClothSlidingSeam(NamedTuple):
    point_position: np.ndarray
    point_velocity: np.ndarray
    tangent: np.ndarray
    slip: np.ndarray
    travel: np.ndarray
    sticking: np.ndarray
    sliding: np.ndarray
    limited: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray


def _locate(knots, coordinate):
    index = np.searchsorted(knots, coordinate, side='right').clip(1, len(knots) - 1) - 1
    fraction = (coordinate - knots[index]) / (knots[index + 1] - knots[index])
    return index, fraction


def cloth_sliding_seam(position, velocity, edges, knots, coordinate, limits, stiffness,
                       tangent_stiffness, friction, damping=0.0, slip=0.0, active=True,
                       fixed=False) -> ClothSlidingSeam:
    """Advance a rate-independent stitch on two independently sampled polylines.

    Node states are (env, node, 3). Each side has a 1D node list and strictly
    increasing material knots. Each (stitch, 2) coordinate row pairs a fixed
    material point on side 0 with a neutral location on side 1. Limits are
    signed material offsets containing zero, broadcast to (env, stitch, 2).
    Pass slip back as history (same offsets); disconnection clears it.
    Coefficients, slip and active broadcast to (env, stitch), fixed to (env, node).

    Project anchor minus rail onto the old rail tangent. The tangential spring
    yields at friction (force units); walk the excess extension in current arc
    length, retaining any blocked load at a stop. This explicit update transports
    the returned scalar force onto the new tangent, not an iterative closest-point
    solve at corners. Transverse stiffness and damping use the final material
    points and velocities. Collapsed rail spans cost no travel; an entirely
    collapsed rail holds history without loads. Point forces are ordered 0, 1.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node vectors (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise TypeError('expected matching float32 or float64 states')
    anchor, rail = map(np.asarray, edges)
    left, right = (np.asarray(side, dtype=dtype) for side in knots)
    for nodes, grid in ((anchor, left), (rail, right)):
        if nodes.ndim != 1 or nodes.dtype.kind not in 'iu' or nodes.size < 2:
            raise ValueError('expected at least two node indices per side')
        if np.any(nodes < 0) or np.any(nodes >= position.shape[1]):
            raise IndexError('cloth node index out of bounds')
        if grid.shape != nodes.shape or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
            raise ValueError('expected increasing finite material knots per side')
    coordinate = np.asarray(coordinate, dtype=dtype)
    if coordinate.ndim != 2 or coordinate.shape[1] != 2 or not np.isfinite(coordinate).all():
        raise ValueError('expected finite coordinates (stitch, 2)')
    shape = (len(position), len(coordinate))
    active = np.broadcast_to(active, shape)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if active.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean active and fixed masks')

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    stiffness, tangent_stiffness, friction, damping = map(field, (stiffness, tangent_stiffness, friction, damping))
    for value in (stiffness, tangent_stiffness, friction, damping):
        if not np.all(np.isfinite(value) & (value >= 0)):
            raise ValueError('expected finite nonnegative coefficients')
    base, neutral = coordinate.T
    lower, upper = np.moveaxis(np.broadcast_to(np.asarray(limits, dtype=dtype), shape + (2,)), -1, 0)
    old = np.where(active, field(slip), 0)
    if not (np.all((base >= left[0]) & (base <= left[-1])) and
            np.all((lower <= 0) & (upper >= 0) & (neutral + lower >= right[0]) & (neutral + upper <= right[-1])) and
            np.all((lower <= old) & (old <= upper))):
        raise ValueError('coordinates, limits or slip outside material range')

    env = np.arange(len(position))[:, None]
    delta = np.diff(position[:, rail], axis=1)
    length = np.linalg.norm(delta, axis=-1)
    arc = np.zeros((len(position), len(rail)), dtype=dtype)
    arc[:, 1:] = np.cumsum(length, axis=1)

    def distance(offset):
        index, fraction = _locate(right, neutral + offset)
        return arc[env, index] + fraction * length[env, index]

    def segment(distance):
        index = (arc[:, None, 1:] <= distance[..., None]).sum(axis=-1)
        last = (arc[:, 1:] < arc[:, -1:]).sum(axis=-1)
        index = np.minimum(index, last[:, None])
        span = length[env, index]
        return index, np.where(span > 0, span, 1)

    def sample(nodes, grid, location):
        index, fraction = _locate(grid, location)
        pair = nodes[index[..., None] + np.arange(2)]
        weights = np.stack((1 - fraction, fraction), axis=-1)
        return pair, weights

    def interpolate(state, pair, weights):
        return (state[env[..., None], pair] * weights[..., None]).sum(axis=-2)

    support = sample(anchor, left, np.broadcast_to(base, shape))
    start = interpolate(position, *support)
    previous = interpolate(position, *sample(rail, right, neutral + old))
    origin = distance(old)
    index, span = segment(origin)
    axis = delta[env, index] / span[..., None]
    trial = tangent_stiffness * ((start - previous) * axis).sum(axis=-1)
    valid = active & (arc[:, -1:] > 0)
    moving = valid & (np.abs(trial) > friction)
    excess = trial - np.copysign(friction, trial)
    request = np.where(moving, excess / np.where(tangent_stiffness > 0, tangent_stiffness, 1), 0)
    low, high = distance(lower), distance(upper)
    target = np.clip(origin + request, low, high)
    limited = moving & np.where(trial > 0, target == high, target == low)
    index, span = segment(target)
    fraction = (target - arc[env, index]) / span
    offset = right[index] + fraction * (right[index + 1] - right[index]) - neutral
    offset = np.where(limited, np.where(trial > 0, upper, lower), offset)
    updated = np.where(moving, np.clip(offset, lower, upper), old)
    travel = target - origin
    tangent = delta[env, index] / span[..., None]
    slider = sample(rail, right, neutral + updated)
    points = np.stack((start, interpolate(position, *slider)), axis=2)
    speeds = np.stack((interpolate(velocity, *support), interpolate(velocity, *slider)), axis=2)
    link = (stiffness[..., None] * (points[:, :, 1] - start)
            + damping[..., None] * (speeds[:, :, 1] - speeds[:, :, 0]))
    axial = np.where(limited, trial - tangent_stiffness * travel, np.clip(trial, -friction, friction))
    force = link - ((link * tangent).sum(axis=-1) + axial)[..., None] * tangent
    force = np.where(valid[..., None], force, 0)
    loads = np.zeros_like(position)
    for (pair, weights), load in ((support, force), (slider, -force)):
        np.add.at(loads, (env[..., None], pair), weights[..., None] * load[..., None, :])
    return ClothSlidingSeam(points, speeds, tangent, updated, travel, valid & ~moving, moving & ~limited,
                            limited, np.stack((force, -force), axis=2), loads, np.where(fixed[..., None], -loads, 0))
