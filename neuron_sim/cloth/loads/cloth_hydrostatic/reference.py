"""Hydrostatic loading of oriented linear cloth triangles."""

from typing import NamedTuple

import numpy as np


class ClothHydrostatic(NamedTuple):
    face_force: np.ndarray
    node_force: np.ndarray
    total_force: np.ndarray
    total_moment: np.ndarray
    reaction: np.ndarray


def _weights(depth):
    """Integrate positive depth times each shape function per unit face area.

    D, M, S are sorted by depth. P, Q, R terminate wet edges DM, DS, MS.
    On DPQ the depths are (deep, wet_mid, 0); on MRQ only M is wet.
    Each subtriangle distributes area * (sum(depths) + local depth) / 12
    to its corners, then interpolates those loads back to D, M, S.
    """
    order = np.argsort(-depth, axis=-1)
    deep, middle, shallow = np.moveaxis(np.take_along_axis(depth, order, axis=-1), -1, 0)
    full = (depth + depth.sum(axis=-1, keepdims=True)) / 12
    cut = (deep > 0) & (shallow < 0)

    def fraction(start, end, mask):
        return np.divide(start, start - end, out=np.zeros_like(start), where=mask)

    along_dm = fraction(deep, middle, cut & (middle < 0))
    along_dm = np.where(middle >= 0, 1, along_dm)
    along_ds = fraction(deep, shallow, cut)
    along_ms = fraction(middle, shallow, cut & (middle > 0))
    remaining_ds = fraction(shallow, deep, cut)

    wet_mid = np.maximum(middle, 0)
    scale = along_dm * along_ds
    at_deep = scale * (2 * deep + wet_mid)
    at_p = scale * (deep + 2 * wet_mid)
    at_q = scale * (deep + wet_mid)
    at_r = remaining_ds * along_ms * wet_mid
    at_q += at_r
    sorted_weights = np.stack((
        at_deep + at_p * (1 - along_dm) + at_q * remaining_ds,
        at_p * along_dm + at_r * (3 - along_ms),
        at_q * along_ds + at_r * along_ms,
    ), axis=-1) / 12
    partial = np.take_along_axis(sorted_weights, np.argsort(order, axis=-1), axis=-1)
    return np.where((shallow >= 0)[..., None], full, partial)


def cloth_hydrostatic(
    position: np.ndarray, faces: np.ndarray, level_minus, level_plus, density_minus, density_plus,
    gravity=(0, 0, -9.81), fixed=False,
) -> ClothHydrostatic:
    """Apply p_minus - p_plus along the current winding normal.

    Positions (E,V,3) are float32/64; faces (F,3) are shared. Free surface
    heights along -gravity/|gravity| and nonnegative densities broadcast to
    (E,F), gravity to (E,3), boolean fixed to (E,V). Zero gravity gives zero
    load. Face and node forces include supported vertices. Totals (E,3) are
    applied force and moment about the world origin, excluding reactions.
    Reaction (E,V,3) cancels the applied force at each fixed vertex.
    """
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected position (env, vertex, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 positions')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face vertex out of bounds')
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed flags')

    gravity = np.broadcast_to(np.asarray(gravity, dtype=dtype), (len(position), 3))
    magnitude = np.linalg.norm(gravity, axis=-1, keepdims=True)
    up = np.divide(-gravity, magnitude, out=np.zeros_like(gravity), where=magnitude > 0)
    height = np.sum(position * up[:, None], axis=-1)[:, faces]
    start, first, second = np.moveaxis(position[:, faces], 2, 0)
    area_vector = np.cross(first - start, second - start) / 2

    def side(level, density):
        level = np.broadcast_to(np.asarray(level, dtype=dtype), height.shape[:2])
        density = np.broadcast_to(np.asarray(density, dtype=dtype), height.shape[:2])
        if not np.all(density >= 0):
            raise ValueError('expected nonnegative density')
        return (density * magnitude)[..., None] * _weights(level[..., None] - height)

    pressure = side(level_minus, density_minus) - side(level_plus, density_plus)
    corner = pressure[..., None] * area_vector[:, :, None]
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), faces), corner)
    reaction = np.where(fixed[..., None], -node_force, 0)
    return ClothHydrostatic(corner.sum(axis=2), node_force, node_force.sum(axis=1),
                            np.cross(position, node_force).sum(axis=1), reaction)
