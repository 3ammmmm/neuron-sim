# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/ray.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Local-frame primitive rays: broadcast (...,3), return t or -1 in input precision.

Quadratic rejection follows engine_ray.c: det < 0 or a < mjMINVAL.
Directions need not be normalized; returned t parametrizes pnt + t * vec.
"""

import numpy as np

from neuron_sim.primitives.ray_prim.static import BOX_AXIS, BOX_IFACE, BOX_SIDE, MINVAL


def _quad_roots(a, b, c):
    a, b, c = np.broadcast_arrays(a, b, c)
    det = b * b - a * c
    valid = (det >= 0) & (a >= MINVAL)
    radical = np.sqrt(np.maximum(det, 0))
    denominator = np.where(valid, a, 1)
    lower = (-b - radical) / denominator
    upper = (-b + radical) / denominator
    return np.where(valid & (lower >= 0), lower, -1), np.where(valid & (upper >= 0), upper, -1)


def _ray_quad(a, b, c):
    """Nearest nonnegative root of a*t**2 + 2*b*t + c, or -1."""
    lower, upper = _quad_roots(a, b, c)
    return np.where(lower >= 0, lower, upper)


def _inputs(size, pnt, vec):
    pnt, vec = np.asarray(pnt), np.asarray(vec)
    dtype = np.result_type(pnt.dtype, vec.dtype)
    return np.broadcast_arrays(np.asarray(size, dtype=dtype), pnt, vec)


def _nearest(candidates, valid):
    dist = np.min(np.where(valid & (candidates >= 0), candidates, np.inf), axis=-1)
    return np.where(np.isfinite(dist), dist, -1)


def ray_plane(size, pnt, vec):
    """Front-facing plane; nonpositive XY half-sizes denote unbounded axes."""
    size, pnt, vec = _inputs(size, pnt, vec)
    valid = vec[..., 2] <= -MINVAL
    dist = -pnt[..., 2] / np.where(valid, vec[..., 2], 1)
    point = pnt[..., :2] + dist[..., None] * vec[..., :2]
    valid &= np.all((size[..., :2] <= 0) | (np.abs(point) <= size[..., :2]), axis=-1)
    return np.where(valid & (dist >= 0), dist, -1)


def ray_sphere(size, pnt, vec):
    """Sphere of radius size[...,0]."""
    size, pnt, vec = _inputs(size, pnt, vec)
    return _ray_quad(np.sum(vec * vec, axis=-1), np.sum(vec * pnt, axis=-1),
                     np.sum(pnt * pnt, axis=-1) - size[..., 0] ** 2)


def ray_capsule(size, pnt, vec):
    """Z-aligned capsule with radius size[...,0], half-length size[...,1]."""
    size, pnt, vec = _inputs(size, pnt, vec)
    radius2 = size[..., 0] ** 2
    side = _ray_quad(np.sum(vec[..., :2] ** 2, axis=-1),
                     np.sum(vec[..., :2] * pnt[..., :2], axis=-1),
                     np.sum(pnt[..., :2] ** 2, axis=-1) - radius2)
    candidates = [side]
    valid = [np.abs(pnt[..., 2] + side * vec[..., 2]) <= size[..., 1]]
    for sign in (1, -1):
        dif = pnt.copy()
        dif[..., 2] -= sign * size[..., 1]
        roots = _quad_roots(np.sum(vec * vec, axis=-1), np.sum(vec * dif, axis=-1),
                            np.sum(dif * dif, axis=-1) - radius2)
        for root in roots:
            candidates.append(root)
            valid.append(sign * (pnt[..., 2] + root * vec[..., 2]) >= size[..., 1])
    dist = _nearest(np.stack(candidates, axis=-1), np.stack(valid, axis=-1))
    bound = _ray_quad(np.sum(vec * vec, axis=-1), np.sum(vec * pnt, axis=-1),
                      np.sum(pnt * pnt, axis=-1) - (size[..., 0] + size[..., 1]) ** 2)
    return np.where(bound >= 0, dist, -1)


def ray_ellipsoid(size, pnt, vec):
    """Ellipsoid with XYZ half-axes size."""
    size, pnt, vec = _inputs(size, pnt, vec)
    inverse2 = 1 / (size * size)
    scaled_vec = inverse2 * vec
    return _ray_quad(np.sum(scaled_vec * vec, axis=-1), np.sum(scaled_vec * pnt, axis=-1),
                     np.sum(inverse2 * pnt * pnt, axis=-1) - 1)


def ray_box(size, pnt, vec):
    """Axis-aligned box of XYZ half-sizes; test all six face rectangles."""
    size, pnt, vec = _inputs(size, pnt, vec)
    denominator = vec[..., BOX_AXIS]
    valid = np.abs(denominator) > MINVAL
    side = BOX_SIDE.astype(pnt.dtype)
    candidates = (side * size[..., BOX_AXIS] - pnt[..., BOX_AXIS]) / np.where(valid, denominator, 1)
    point = pnt[..., BOX_IFACE] + candidates[..., None] * vec[..., BOX_IFACE]
    valid &= np.all(np.abs(point) <= size[..., BOX_IFACE], axis=-1)
    dist = _nearest(candidates, valid)
    bound = _ray_quad(np.sum(vec * vec, axis=-1), np.sum(vec * pnt, axis=-1),
                      np.sum(pnt * pnt, axis=-1) - np.sum(size * size, axis=-1))
    return np.where(bound >= 0, dist, -1)
