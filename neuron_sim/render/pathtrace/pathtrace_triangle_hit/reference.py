# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/ray.py, src/engine/engine_ray.c (MuJoCo 4.1.0).
# Changes: NumPy over flat (ray, mesh tile) rows; the ray/triangle test in the coefficient-table form of
#   primitives/ray_mesh (both windings, edges included, |denominator| >= 1e-15); nearest face with its
#   barycentric weights.
"""Nearest triangle hit of candidate (ray, mesh tile) rows, on the host in NumPy (device "reference").

A row holds one ray in the frame of a mesh geom and the index of one tile table of the scene: the ray/triangle
coefficient columns of ``TILE`` faces (``Scene.tile_coef``) and their global face indices (``Scene.tile_face``).
For the features ``f = [v, cross(p, v), p, 1]`` of the ray ``p + t v`` the product ``f @ tile_coef[table]``
gives, per face, ``[e01, e12, e20, numerator, denominator]``: the three edge functions and the plane distance
as a fraction. A face is hit when its three edge values share a weak sign (both windings, edges included),
``|denominator| >= 1e-15`` and ``t = numerator / denominator`` lies in ``[0, t_max)``. Padding slots (face -1)
never hit. The nearest face wins; equal distances go to the smaller slot of the tile. The edge values give the
barycentric weights ``(e20 / s, e01 / s)`` of corners 1 and 2, with ``s = e01 + e12 + e20``.
"""

import numpy as np

from neuron_sim.render.pathtrace.pathtrace_scene.static import MISS
from neuron_sim.render.pathtrace.pathtrace_triangle_hit.static import TriangleHit

_ROWS = 4096
_DENOMINATOR = 1e-15


def _rows(scene, table, local_pnt, local_vec, t_max, valid):
    """Check the arguments of ``triangle_hit`` and return them as arrays.

    Returns ``(coef, faces, table, local_pnt, local_vec, t_max, valid, dtype)``: the scene's tile tables
    ``(ntable, 10, 5 T)`` and face indices ``(ntable, T)``, the int64 table index per row (0 on invalid rows), the
    rays and limits in ``dtype`` (float32 or float64, from the ray arrays) and the boolean mask.
    """
    coef = np.asarray(scene.tile_coef)
    faces = np.asarray(scene.tile_face)
    if coef.ndim != 3 or coef.shape[1] != 10 or coef.shape[2] % 5:
        raise ValueError(f'pathtrace: scene.tile_coef must have shape (ntable, 10, 5 * T), got {coef.shape}')
    if faces.shape != (coef.shape[0], coef.shape[2] // 5):
        raise ValueError(f'pathtrace: scene.tile_face must have shape {(coef.shape[0], coef.shape[2] // 5)}, '
                         f'got {faces.shape}')
    valid = np.asarray(valid)
    if valid.dtype != np.bool_:
        raise TypeError(f'pathtrace: valid must be boolean, got {valid.dtype}')
    if valid.ndim != 1:
        raise ValueError(f'pathtrace: valid must have shape (n,), got {valid.shape}')
    n = valid.shape[0]
    table = np.asarray(table)
    if table.dtype == np.bool_ or table.dtype.kind not in 'iu':
        raise TypeError(f'pathtrace: table must hold integers, got {table.dtype}')
    if table.shape != (n,):
        raise ValueError(f'pathtrace: table must have shape ({n},), got {table.shape}')
    local_pnt, local_vec, t_max = np.asarray(local_pnt), np.asarray(local_vec), np.asarray(t_max)
    for name, array, shape in (('local_pnt', local_pnt, (n, 3)), ('local_vec', local_vec, (n, 3)),
                               ('t_max', t_max, (n,))):
        if array.dtype.kind != 'f':
            raise TypeError(f'pathtrace: {name} must be float32 or float64, got {array.dtype}')
        if array.shape != shape:
            raise ValueError(f'pathtrace: {name} must have shape {shape}, got {array.shape}')
    dtype = np.result_type(local_pnt, local_vec)
    if dtype not in (np.float32, np.float64):
        raise TypeError(f'pathtrace: local_pnt and local_vec must be float32 or float64, got {dtype}')
    table = np.where(valid, table, 0).astype(np.int64)
    if valid.any() and (table[valid].min() < 0 or table[valid].max() >= coef.shape[0]):
        raise ValueError(f'pathtrace: table index outside [0, {coef.shape[0]}) on a valid row')
    return (coef, faces, table, local_pnt.astype(dtype, copy=False), local_vec.astype(dtype, copy=False),
            t_max.astype(dtype, copy=False), valid, dtype)


def _features(pnt, vec):
    """The ``(k, 10)`` feature rows ``[v, cross(p, v), p, 1]`` of the rays."""
    return np.concatenate((vec, np.cross(pnt, vec), pnt, np.ones((len(pnt), 1), dtype=pnt.dtype)), axis=1)


def _finish(faces, table, found, t, slot, edges, dtype):
    """Assemble the ``TriangleHit`` of all rows from the nearest slot of each row.

    ``found (n,)`` marks rows with a hit, ``t (n,)`` its distance, ``slot (n,)`` its slot in the row's tile and
    ``edges (n, 3)`` its ``[e01, e12, e20]``; values on other rows are ignored. A slot outside the tile or a padding
    slot counts as a miss. Shared by the reference and the host part of the kernel.
    """
    n = len(table)
    slot = np.asarray(slot, dtype=np.int64)
    found = np.asarray(found, dtype=bool) & (slot >= 0) & (slot < faces.shape[1])
    face = np.full(n, -1, dtype=np.int32)
    face[found] = faces[table[found], slot[found]]
    found &= face >= 0
    face[~found] = -1
    edges = np.asarray(edges, dtype=dtype)
    total = edges.sum(axis=1)
    usable = found & (total != 0)
    bary = np.zeros((n, 2), dtype=dtype)
    bary[usable] = edges[usable][:, (2, 0)] / total[usable, None]
    distance = np.full(n, MISS, dtype=dtype)
    distance[found] = np.asarray(t, dtype=dtype)[found]
    return TriangleHit(distance, face, bary)


def triangle_hit(scene, table, local_pnt, local_vec, t_max, valid):
    """Return the nearest triangle hit of every candidate row as a ``TriangleHit``.

    ``scene`` is the path tracing ``Scene`` (only ``tile_coef`` and ``tile_face`` are read); ``table (n,)`` int, the
    tile table of each row; ``local_pnt``, ``local_vec (n, 3)`` the ray in the mesh geom frame; ``t_max (n,)`` the
    exclusive upper limit of the distance; ``valid (n,)`` bool. Invalid rows and rows without a hit get ``t = MISS``,
    ``face = -1`` and ``bary = 0``. Float32 and float64 rays are accepted and the result has their dtype; an empty
    batch gives empty arrays. Runs on the host on every device that calls it.
    """
    coef, faces, table, pnt, vec, t_max, valid, dtype = _rows(scene, table, local_pnt, local_vec, t_max, valid)
    n = len(table)
    found = np.zeros(n, dtype=bool)
    best = np.zeros(n, dtype=dtype)
    slot = np.zeros(n, dtype=np.int64)
    edges = np.zeros((n, 3), dtype=dtype)
    rows = np.flatnonzero(valid)
    rows = rows[np.argsort(table[rows], kind='stable')]
    starts = np.flatnonzero(np.r_[True, table[rows][1:] != table[rows][:-1]]) if rows.size else np.zeros(0, int)
    for first, stop in zip(starts, (*starts[1:], rows.size), strict=False):
        index = int(table[rows[first]])
        tile_coef = coef[index].astype(dtype, copy=False)
        real = faces[index] >= 0
        for start in range(first, stop, _ROWS):
            part = rows[start:min(start + _ROWS, stop)]
            values = (_features(pnt[part], vec[part]) @ tile_coef).reshape(len(part), -1, 5)
            edge, numerator, denominator = values[..., :3], values[..., 3], values[..., 4]
            inside = np.all(edge >= 0, axis=-1) | np.all(edge <= 0, axis=-1)
            steady = np.abs(denominator) >= _DENOMINATOR
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                distance = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=steady)
                hit = inside & steady & real & (distance >= 0) & (distance < t_max[part, None])
            nearest = np.argmin(np.where(hit, distance, np.inf), axis=1)
            lanes = np.arange(len(part))
            found[part] = hit[lanes, nearest]
            best[part] = distance[lanes, nearest]
            slot[part] = nearest
            edges[part] = edge[lanes, nearest]
    return _finish(faces, table, found, best, slot, edges, dtype)
