"""Mesh bounds of the path tracer in NumPy, on the host (device "reference").

Every valid ray is mapped into the frame of every visible mesh geom (``R^T (p - c)``, ``R^T v``) and tested
against boxes in that frame with the slab test:

    inv  = 1 / v per axis; a zero component uses +MISS (a huge value) and every inverse is clipped to
           [-MISS, MISS], so no product is ever 0 * inf
    t0   = (lo - p) inv,  t1 = (hi - p) inv
    near = max over axes of min(t0, t1),  far = min over axes of max(t0, t1)
    hit  = near <= far  and  far >= 0  and  max(near, 0) < t_max;  entry = max(near, 0)

Level 1 tests the mesh box of each mesh geom (``scene.mesh_aabb``). Level 2 tests the boxes of that geom's
instance tiles (``scene.tile_aabb``) only for the rays that passed level 1. Rays are taken in chunks of at most
``_BUDGET`` rays per mesh geom, and level 2 in chunks of at most ``_BUDGET`` (ray, tile) pairs, so the
temporaries stay small however many rays and tiles the scene has. Every pair that passes both levels becomes one
row of the result; the rows are sorted by ``(env, ray, entry, tile)``. No array over all rays and all tiles is
ever formed. The boxes are padded by the scene epsilon, so a ray that hits a face always keeps the tile of that
face, entered no later than the hit.

Why tile boxes and no bounding volume hierarchy. The tiles are Morton-ordered runs of ``TILE`` faces with one box
each, and every ray is tested against every tile box of the meshes whose box it enters. A hierarchy over the tile
boxes was considered and not built:

1. On the chip a lane cannot leave a loop early, so a stackless traversal with a fixed iteration count must
   always run its worst case: ``2 T - 1`` node steps for ``T`` tiles, each a dozen dependent instructions on one
   value per lane. The tile test is one pass of the same dozen instructions with all ``T`` tiles along the free
   axis, so for any realistic ``T`` (tens to a few thousand) it issues roughly ``T`` times fewer instructions.
2. Both give the same candidate tiles, and the triangle test of a candidate (one tensor-engine product and about
   twenty vector instructions over the columns of a tile) dominates the cost; a hierarchy does not reduce it.
3. On the host the slab test vectorises over rays and tiles in NumPy, while a traversal per ray takes ``T``
   dependent gather steps.

The intersection then tests the candidates front to back (see ``pathtrace_intersect.host``), which skips most
tiles behind the first hit.
"""

import numpy as np

from neuron_sim.render.pathtrace.pathtrace_mesh_bounds.static import MeshBounds
from neuron_sim.render.pathtrace.pathtrace_scene.static import MISS, Scene

_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))
# Most rays transformed at once per mesh geom, and most (ray, tile) pairs tested at once in level 2.
_BUDGET = 1 << 20


def _array(name, value, shape):
    """``value`` as a floating array of ``shape``; TypeError for other dtypes, ValueError for other shapes."""
    array = np.asarray(value)
    if array.dtype not in _FLOATS:
        raise TypeError(f'pathtrace_mesh_bounds: {name} must be float32 or float64, got {array.dtype}')
    if array.shape != shape:
        raise ValueError(f'pathtrace_mesh_bounds: {name} must have shape {shape}, got {array.shape}')
    return array


def _inputs(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid):
    """Check the arguments of ``mesh_bounds``.

    Returns ``(geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid, dtype)`` with ``geom_xmat`` as
    ``(nenv, ngeom, 3, 3)``. The arrays keep their own dtypes; ``dtype`` is their common result type.
    """
    if not isinstance(scene, Scene):
        raise TypeError('pathtrace_mesh_bounds: scene must be a pathtrace Scene')
    valid = np.asarray(valid)
    if valid.dtype != np.bool_:
        raise TypeError(f'pathtrace_mesh_bounds: valid must be boolean, got {valid.dtype}')
    if valid.ndim != 2:
        raise ValueError(f'pathtrace_mesh_bounds: valid must have shape (nenv, nray), got {valid.shape}')
    nenv, nray = valid.shape
    ngeom = len(scene.geom_type)
    geom_xpos = _array('geom_xpos', geom_xpos, (nenv, ngeom, 3))
    matrix = np.asarray(geom_xmat)
    if matrix.shape == (nenv, ngeom, 9):
        matrix = matrix.reshape(nenv, ngeom, 3, 3)
    geom_xmat = _array('geom_xmat', matrix, (nenv, ngeom, 3, 3))
    ray_pnt = _array('ray_pnt', ray_pnt, (nenv, nray, 3))
    ray_vec = _array('ray_vec', ray_vec, (nenv, nray, 3))
    t_max = _array('t_max', t_max, (nenv, nray))
    dtype = np.result_type(geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max)
    return geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid, dtype


def _empty(dtype):
    """The result without candidates: zero rows."""
    index = np.zeros(0, np.int32)
    return MeshBounds(index, index.copy(), index.copy(), np.zeros(0, dtype), np.zeros((0, 3), dtype),
                      np.zeros((0, 3), dtype))


def _sorted(parts, dtype):
    """``MeshBounds`` of the row blocks ``parts`` (tuples ``(env, ray, tile, entry, local_pnt, local_vec)``).

    The rows are sorted by ``(env, ray, entry, tile)`` with a stable sort. Shared by the reference and the host
    part of the kernel.
    """
    if not parts:
        return _empty(dtype)
    env, ray, tile, entry, local_pnt, local_vec = (np.concatenate(column) for column in zip(*parts, strict=True))
    order = np.lexsort((tile, entry, ray, env))
    return MeshBounds(env[order].astype(np.int32), ray[order].astype(np.int32), tile[order].astype(np.int32),
                      entry[order].astype(dtype, copy=False), local_pnt[order].astype(dtype, copy=False),
                      local_vec[order].astype(dtype, copy=False))


def _local(vector, rotation):
    """``R^T x`` of ``(n, 3)`` vectors with ``(n, 3, 3)`` rotations: component j is ``sum_i R[i, j] x_i``.

    The sum runs in the fixed order i = 0, 1, 2, so a ray gets the same local values in any chunk.
    """
    return (vector[:, 0, None] * rotation[:, 0] + vector[:, 1, None] * rotation[:, 1]
            + vector[:, 2, None] * rotation[:, 2])


def _inverse(vector):
    """Per-axis ``1 / v`` with +MISS for zero components, clipped to [-MISS, MISS]."""
    moving = vector != 0
    with np.errstate(divide='ignore', over='ignore'):
        inverse = np.clip(1 / np.where(moving, vector, 1), -MISS, MISS)
    return np.where(moving, inverse, MISS).astype(vector.dtype, copy=False)


def _slab(low, high, point, inverse, t_max):
    """Slab test of rays against boxes ``[low, high]`` (all broadcast over the leading axes, last axis xyz).

    Returns ``(hit, entry)`` without the last axis; ``entry = max(near, 0)`` also where ``hit`` is False.
    """
    with np.errstate(over='ignore', invalid='ignore'):
        t0 = (low - point) * inverse
        t1 = (high - point) * inverse
    near = np.minimum(t0, t1).max(axis=-1)
    far = np.maximum(t0, t1).min(axis=-1)
    entry = np.maximum(near, 0)
    return (near <= far) & (far >= 0) & (entry < t_max), entry


def _instance(column, first, stop, center, rotation, mesh_box, tile_box, env, ray, rays, limits, dtype):
    """Yield the row blocks of mesh geom ``column`` (instance tiles ``first .. stop``) for the lanes ``env, ray``.

    ``center (nenv, 3)`` and ``rotation (nenv, 3, 3)`` are the geom pose per environment; ``rays`` is
    ``(ray_pnt, ray_vec)`` and ``limits`` the ``(nenv, nray)`` ray lengths.
    """
    ray_pnt, ray_vec = rays
    boxes = tile_box[first:stop]
    step = max(1, _BUDGET // (stop - first))
    for begin in range(0, env.size, _BUDGET):
        e, r = env[begin:begin + _BUDGET], ray[begin:begin + _BUDGET]
        matrix = rotation[e]
        point = _local(ray_pnt[e, r].astype(dtype, copy=False) - center[e], matrix)
        vector = _local(ray_vec[e, r].astype(dtype, copy=False), matrix)
        inverse = _inverse(vector)
        limit = limits[e, r].astype(dtype, copy=False)
        passed, _ = _slab(mesh_box[column, 0], mesh_box[column, 1], point, inverse, limit)
        index = np.flatnonzero(passed)
        for low in range(0, index.size, step):
            pick = index[low:low + step]
            hit, entry = _slab(boxes[:, 0], boxes[:, 1], point[pick, None], inverse[pick, None],
                               limit[pick, None])
            row, col = np.nonzero(hit)
            lane = pick[row]
            yield e[lane], r[lane], first + col, entry[row, col], point[lane], vector[lane]


def mesh_bounds(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid):
    """Return the candidate mesh tiles of every ray as ``MeshBounds`` rows.

    ``scene`` is the path tracing ``Scene``; ``geom_xpos`` ``(nenv, ngeom, 3)`` and ``geom_xmat``
    ``(nenv, ngeom, 3, 3)`` (or ``(nenv, ngeom, 9)``) are the geom poses; ``ray_pnt`` and ``ray_vec``
    ``(nenv, nray, 3)`` the world rays (unit directions); ``t_max`` ``(nenv, nray)`` the ray lengths (``MISS``:
    unbounded); ``valid`` ``(nenv, nray)`` marks real lanes. Inputs are float32 or float64; the float fields of
    the result have their common dtype. A tile is a candidate when the ray enters both its mesh box and its own
    box at a distance in ``[0, t_max)``; each candidate is one row, rows sorted by ``(env, ray, entry, tile)``.
    Invalid lanes, a scene without mesh geoms and an empty batch give no rows. Raises TypeError for wrong dtypes
    or a scene of the wrong type and ValueError for wrong shapes. Runs on the host.
    """
    geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid, dtype = _inputs(
        scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
    geoms = np.asarray(scene.mesh_geoms)
    if not len(geoms) or not len(scene.tile_instance) or not valid.any():
        return _empty(dtype)
    env, ray = np.nonzero(valid)
    start = np.asarray(scene.instance_start)
    mesh_box = np.asarray(scene.mesh_aabb).astype(dtype, copy=False)
    tile_box = np.asarray(scene.tile_aabb).astype(dtype, copy=False)
    parts = []
    for column, geom in enumerate(geoms):
        first, stop = int(start[column]), int(start[column + 1])
        if stop == first:
            continue
        center = geom_xpos[:, geom].astype(dtype, copy=False)
        rotation = geom_xmat[:, geom].astype(dtype, copy=False)
        parts.extend(_instance(column, first, stop, center, rotation, mesh_box, tile_box, env, ray,
                               (ray_pnt, ray_vec), t_max, dtype))
    return _sorted(parts, dtype)
