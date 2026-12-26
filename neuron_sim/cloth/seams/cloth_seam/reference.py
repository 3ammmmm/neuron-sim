"""Linear cloth stitches between material points on independently meshed edges."""

from typing import NamedTuple

import numpy as np


class ClothSeam(NamedTuple):
    point_position: np.ndarray
    point_velocity: np.ndarray
    gap: np.ndarray
    relative_velocity: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    energy: np.ndarray


def cloth_seam(position, velocity, edges, coordinate, stiffness, damping,
               rest_gap=0.0, fixed=False, active=True) -> ClothSeam:
    """Connect two points per stitch with a world-space spring and dashpot.

    Node states are matching float32/64 (env, node, 3). Static edges index
    (seam, side, endpoint), with two sides and two endpoints. Material
    coordinates broadcast to (seam, 2); 0 selects the first endpoint.
    Stiffness, damping and active broadcast to (env, seam), fixed to
    (env, node). Gap is side 1 minus side 0 minus the prescribed offset
    rest_gap, broadcast to (env, seam, 3). Relative velocity is 1 minus 0.

    Point fields are (env, seam, side, 3). Disabled stitches retain geometry
    and speeds but produce no force or energy. Node loads include prescribed
    nodes; reaction balances the assembled load only on those nodes.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node vectors (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise TypeError('expected matching float32 or float64 states')
    edges = np.asarray(edges)
    if edges.ndim != 3 or edges.shape[1:] != (2, 2) or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edge pairs (seam, 2, 2)')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise IndexError('cloth node index out of bounds')
    shape = (len(position), len(edges))
    active = np.broadcast_to(active, shape)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if active.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean active and fixed masks')
    coordinate = np.broadcast_to(np.asarray(coordinate, dtype=dtype), edges.shape[:2])
    if not np.all((coordinate >= 0) & (coordinate <= 1)):
        raise ValueError('material coordinates must lie in [0, 1]')

    def coefficient(value):
        field = np.where(active, np.broadcast_to(np.asarray(value, dtype=dtype), shape), 0)
        if not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError('expected finite nonnegative active coefficients')
        return field

    weights = np.stack((1 - coordinate, coordinate), axis=-1)[..., None]
    points = (position[:, edges] * weights).sum(axis=-2)
    speeds = (velocity[:, edges] * weights).sum(axis=-2)
    offset = np.broadcast_to(np.asarray(rest_gap, dtype=dtype), shape + (3,))
    gap = points[:, :, 1] - points[:, :, 0] - offset
    relative = speeds[:, :, 1] - speeds[:, :, 0]
    extension = np.where(active[..., None], gap, 0)
    elastic = coefficient(stiffness)[..., None] * extension
    energy = 0.5 * (elastic * extension).sum(axis=-1)
    force = elastic + coefficient(damping)[..., None] * np.where(active[..., None], relative, 0)
    pair = np.stack((force, -force), axis=2)
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), edges), weights * pair[..., None, :])
    reaction = np.where(fixed[..., None], -node_force, 0)
    return ClothSeam(points, speeds, gap, relative, pair, node_force, reaction, energy)
