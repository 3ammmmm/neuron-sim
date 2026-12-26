"""Host composition of the intersection stages: nearest primitive or mesh hit of every ray, with normals, uv and
tangents.

``trace`` takes the three stage functions as an ``IntersectStages`` and runs, for a ``(nenv, nray)`` batch:

1. ``primitive_hit``: the nearest analytic primitive (plane, sphere, capsule, ellipsoid, cylinder, box). A plane
   hit gets the plane's x axis (``geom_xmat[env, geom][:, 0]``) as its tangent.
2. When the scene has mesh tiles, ``mesh_bounds`` with the limit ``min(t_max, primitive t)``: a mesh tile whose
   box starts beyond the primitive hit is never a candidate. The result is a list of candidate rows
   ``(env, ray, instance tile)``, front to back per ray, each with its entry distance and its ray in the mesh
   geom frame.
3. Pass 1: the first candidate row of every ray (the smallest entry) goes through ``triangle_hit``. A ray whose
   row hits lowers its own limit to that distance.
4. Pass 2: every other row whose entry is not beyond the lowered limit goes through ``triangle_hit``. A triangle
   inside a tile box is never nearer than the box entry, so a skipped row can neither win nor tie; ``<=`` keeps
   the rows that may tie. Both passes test against the original limit, so every tested row gives the same result
   as a test of all rows at once.
5. The host keeps the nearest row of every ray (equal distances: the smaller instance tile index, by a stable
   lexsort). The triangle limit is ``min(t_max, primitive t)``, so a winning triangle is always nearer than the
   primitive; on an equal distance the primitive stays.
6. Mesh attributes on the host, from the scene's corner tables in the mesh frame, rotated to world space by the
   geom's ``geom_xmat``: the face normal ``normalize(cross(v1 - v0, v2 - v0))``, the shading normal
   ``normalize(b0 n0 + b1 n1 + b2 n2)`` of the corner normals turned to the side of the face normal, the
   texture coordinates ``b0 uv0 + b1 uv1 + b2 uv2`` and the tangent ``scene.face_tangent`` of the face, rotated.
7. Tangents have four columns. Columns 0..2 are made perpendicular to the shading normal (Gram-Schmidt) and
   unit; a tangent that is zero or parallel to the shading normal stays zero, as do the tangents of other
   primitives. Column 3 is the handedness ``w`` of the texture coordinates: the face's ``w`` on mesh hits
   (a ``face_tangent`` table of width 3, or none, reads as ``+1``), ``+1`` on every other hit. Geom poses are
   rotations, so ``w`` needs no change in world space.
8. Misses and invalid lanes: ``t = MISS``, ``geomid = -1``, ``face = -1`` and zero vectors (the tangent's
   column 3 included).

The result equals a single test of every candidate row: the two passes only skip rows that cannot change it.

What runs where: everything in this module runs on the host. The stage functions decide where the math runs:
the reference functions on the host ("reference" device), the kernel device entries in the NKI simulator
("simulator") or as standalone launches on a NeuronCore ("trainium"). This module imports no kernel code; the
caller passes the stages in.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from neuron_sim.render.pathtrace.pathtrace_intersect.static import Hit
from neuron_sim.render.pathtrace.pathtrace_math.reference import normalize
from neuron_sim.render.pathtrace.pathtrace_mesh_bounds.static import MeshBounds
from neuron_sim.render.pathtrace.pathtrace_scene.static import MISS
from neuron_sim.types import GeomType

_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))
# A tangent shorter than this after removing its normal part (unit inputs) is treated as missing.
_PARALLEL = 1e-6


class IntersectStages(NamedTuple):
    """The three stage functions ``trace`` composes, all with the parameters of their reference functions.

    primitive_hit  ``(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid) -> PrimitiveHit``
    mesh_bounds    ``(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid) -> MeshBounds``
    triangle_hit   ``(scene, table, local_pnt, local_vec, t_max, valid) -> TriangleHit``
    """

    primitive_hit: Callable
    mesh_bounds: Callable
    triangle_hit: Callable


def _inputs(ray_pnt, ray_vec, t_max, valid):
    """Check the ray arguments of ``trace``.

    Returns ``(ray_pnt, ray_vec, t_max, valid, dtype)``: the rays in their common dtype (float32 or float64),
    ``t_max`` broadcast to ``(nenv, nray)`` in that dtype and clipped to ``MISS`` (a larger limit means the
    same: unbounded), and ``valid`` broadcast to ``(nenv, nray)``. The geom poses are checked by the stages.
    """
    ray_pnt, ray_vec = np.asarray(ray_pnt), np.asarray(ray_vec)
    if ray_pnt.ndim != 3 or ray_pnt.shape[-1] != 3 or ray_vec.shape != ray_pnt.shape:
        raise ValueError('pathtrace_intersect: ray_pnt and ray_vec must both have shape (nenv, nray, 3), '
                         f'got {ray_pnt.shape} and {ray_vec.shape}')
    dtype = np.result_type(ray_pnt, ray_vec)
    if dtype not in _FLOATS:
        raise TypeError(f'pathtrace_intersect: rays must be float32 or float64, got {dtype}')
    shape = ray_pnt.shape[:2]
    t_max, valid = np.asarray(t_max), np.asarray(valid)
    if t_max.dtype == np.bool_ or t_max.dtype.kind not in 'fiu':
        raise TypeError(f'pathtrace_intersect: t_max must be real, got {t_max.dtype}')
    if valid.dtype != np.bool_:
        raise TypeError(f'pathtrace_intersect: valid must be bool, got {valid.dtype}')
    try:
        t_max = np.broadcast_to(t_max, shape)
        valid = np.broadcast_to(valid, shape)
    except ValueError as error:
        raise ValueError(f'pathtrace_intersect: t_max and valid must have shape {shape}') from error
    with np.errstate(over='ignore'):
        t_max = np.minimum(t_max.astype(dtype), dtype.type(MISS))
    return ray_pnt.astype(dtype, copy=False), ray_vec.astype(dtype, copy=False), t_max, valid, dtype


def _test(stages, scene, bounds, rows, limit):
    """Run ``triangle_hit`` on the candidate ``rows`` (indices into ``bounds``) with the lane limits ``limit``.

    Returns the ``(t, face, bary)`` arrays of those rows.
    """
    env, ray, tile = bounds.env[rows], bounds.ray[rows], bounds.tile[rows]
    result = stages.triangle_hit(scene, np.asarray(scene.tile_table)[tile], bounds.local_pnt[rows],
                                 bounds.local_vec[rows], limit[env, ray], np.ones(rows.size, dtype=bool))
    return np.asarray(result.t), np.asarray(result.face), np.asarray(result.bary)


def _candidates(bounds, valid):
    """The candidate rows of ``bounds`` on valid lanes, sorted by ``(env, ray, entry, tile)``, or None if none.

    Returns a ``MeshBounds`` of NumPy arrays with ``env``, ``ray`` and ``tile`` as int64. The stages already sort
    their rows; the stable sort here makes the order a guarantee of this module whatever stage is passed in.
    """
    env, ray, tile = (np.asarray(value, dtype=np.int64) for value in (bounds.env, bounds.ray, bounds.tile))
    entry = np.asarray(bounds.entry)
    order = np.flatnonzero(valid[env, ray])
    if not order.size:
        return None
    order = order[np.lexsort((tile[order], entry[order], ray[order], env[order]))]
    return MeshBounds(env[order], ray[order], tile[order], entry[order], np.asarray(bounds.local_pnt)[order],
                      np.asarray(bounds.local_vec)[order])


def _nearest_triangles(stages, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, limit, valid):
    """The nearest triangle of every ray that has one closer than ``limit``, or None when no ray has one.

    Candidates come from ``mesh_bounds``; ``triangle_hit`` tests them front to back in two passes (module
    docstring, steps 3 and 4). Returns ``(env, ray, instance, t, face, bary)``, one entry per such ray:
    ``instance`` indexes ``scene.mesh_geoms``, ``bary`` holds the weights of corners 1 and 2.
    """
    bounds = _candidates(stages.mesh_bounds(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, limit, valid), valid)
    if bounds is None:
        return None
    nray = valid.shape[1]
    lane = bounds.env * nray + bounds.ray
    first = np.ones(lane.size, dtype=bool)
    first[1:] = lane[1:] != lane[:-1]
    # Pass 1: the front row of every ray.
    rows = np.flatnonzero(first)
    t, face, bary = _test(stages, scene, bounds, rows, limit)
    hit = face >= 0
    reach = np.array(limit, copy=True)
    env, ray = bounds.env[rows[hit]], bounds.ray[rows[hit]]
    reach[env, ray] = np.minimum(reach[env, ray], np.asarray(t[hit], dtype=reach.dtype))
    # Pass 2: the other rows that start no later than the nearest hit of pass 1.
    rest = np.flatnonzero(~first)
    rest = rest[bounds.entry[rest] <= reach[bounds.env[rest], bounds.ray[rest]]]
    if rest.size:
        t2, face2, bary2 = _test(stages, scene, bounds, rest, limit)
        rows = np.concatenate((rows, rest))
        t, face, bary = np.concatenate((t, t2)), np.concatenate((face, face2)), np.concatenate((bary, bary2))
    found = face >= 0
    if not found.any():
        return None
    rows, t, face, bary = rows[found], t[found], face[found], bary[found]
    env, ray, tile = bounds.env[rows], bounds.ray[rows], bounds.tile[rows]
    instance = np.asarray(scene.tile_instance)[tile]
    # Scatter-min per ray: sort by ray, then distance, then instance tile index; keep the first row of each ray.
    lane = env * nray + ray
    order = np.lexsort((tile, t, lane))
    keep = np.ones(order.size, dtype=bool)
    keep[1:] = lane[order][1:] != lane[order][:-1]
    pick = order[keep]
    return env[pick], ray[pick], instance[pick], t[pick], face[pick], bary[pick]


def _tangent(tangent, shading):
    """Unit tangents ``(..., 3)`` perpendicular to the unit ``shading`` normals (Gram-Schmidt), in float64.

    A tangent that is zero, or parallel to its normal within ``_PARALLEL``, becomes zero. Takes and returns the
    three direction columns only; the handedness column is handled by the callers.
    """
    tangent = np.asarray(tangent, dtype=np.float64)
    shading = np.asarray(shading, dtype=np.float64)
    tangent = tangent - np.sum(tangent * shading, axis=-1, keepdims=True) * shading
    length = np.linalg.norm(tangent, axis=-1, keepdims=True)
    usable = length > _PARALLEL
    return np.where(usable, tangent / np.where(usable, length, 1.), 0.)


def _mesh_attributes(scene, rotation, face, bary):
    """World geometric normal, shading normal, texture coordinates and tangent of mesh hits, in float64.

    ``rotation (n, 3, 3)`` is the geom rotation of each hit, ``face (n,)`` the global face index and
    ``bary (n, 2)`` the weights of corners 1 and 2. A degenerate normal falls back to the other one. The tangent
    ``(n, 4)`` is ``scene.face_tangent`` of the face: columns 0..2 rotated to world space and made perpendicular
    to the shading normal, column 3 the face handedness ``w`` (+1 or -1). A ``face_tangent`` table of width 3
    reads as ``w = +1``; a scene without face tangents gives zero directions and ``w = +1``.
    """
    rotation = np.asarray(rotation, dtype=np.float64)
    bary = np.asarray(bary, dtype=np.float64)
    weights = np.column_stack((1 - bary[:, 0] - bary[:, 1], bary[:, 0], bary[:, 1]))
    corners = np.asarray(scene.corner_vertex)[face].astype(np.float64)
    normals = np.asarray(scene.corner_normal)[face].astype(np.float64)
    coords = np.asarray(scene.corner_uv)[face].astype(np.float64)
    geometric = normalize(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
    smooth = normalize(np.einsum('nc,nci->ni', weights, normals))
    geometric = np.einsum('nij,nj->ni', rotation, geometric)
    smooth = np.einsum('nij,nj->ni', rotation, smooth)
    flat = ~np.any(geometric != 0, axis=-1)
    geometric[flat] = smooth[flat]
    bare = ~np.any(smooth != 0, axis=-1)
    smooth[bare] = geometric[bare]
    flip = np.sum(smooth * geometric, axis=-1) < 0
    smooth[flip] = -smooth[flip]
    # Face tangents come from the scene tables; older scene tables without them give zero tangents, and tables
    # of width 3 (no handedness column) read as right-handed.
    table = getattr(scene, 'face_tangent', None)
    local = (np.zeros((len(face), 3)) if table is None or not np.size(table)
             else np.asarray(table)[face].astype(np.float64))
    handedness = np.where(local[:, 3] < 0, -1., 1.) if local.shape[1] > 3 else np.ones(len(face))
    tangent = _tangent(np.einsum('nij,nj->ni', rotation, local[:, :3]), smooth)
    tangent = np.concatenate((tangent, handedness[:, None]), axis=1)
    return geometric, smooth, np.einsum('nc,nci->ni', weights, coords), tangent


def _plane_tangents(scene, geom_xmat, geomid, shading, nenv):
    """Tangents of primitive hits ``(nenv, nray, 4)`` float64.

    Columns 0..2: the plane's x axis on plane hits, else zero. Column 3 (handedness): +1 on every lane; ``trace``
    zeroes it on misses and invalid lanes.
    """
    tangent = np.zeros((*geomid.shape, 4))
    tangent[..., 3] = 1.
    geom_type = np.asarray(scene.geom_type)
    if not geom_type.size:
        return tangent
    plane = (geomid >= 0) & (geom_type[np.maximum(geomid, 0)] == GeomType.PLANE)
    if not plane.any():
        return tangent
    env, ray = np.nonzero(plane)
    matrix = np.asarray(geom_xmat).reshape(nenv, len(geom_type), 3, 3)
    tangent[env, ray, :3] = _tangent(matrix[env, geomid[env, ray], :, 0], shading[env, ray])
    return tangent


def trace(stages, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid):
    """Return the nearest hit of every ray with the scene's visible primitives and meshes, as a ``Hit``.

    stages     an ``IntersectStages`` of the three stage functions (all reference or all kernel entries).
    scene      the ``pathtrace_scene`` ``Scene``.
    geom_xpos  (nenv, ngeom, 3) geom positions; geom_xmat (nenv, ngeom, 3, 3) or (nenv, ngeom, 9) rotations.
    ray_pnt    (nenv, nray, 3) origins; ray_vec (nenv, nray, 3) unit directions.
    t_max      (nenv, nray) exclusive limit of the hit distance (``MISS``: unbounded), broadcast if smaller.
    valid      (nenv, nray) bool; invalid lanes return a miss.

    A hit is accepted at ``0 <= t < t_max``; the nearest wins. Between primitives equal distances go to the
    smaller geom id, between mesh tiles to the smaller instance tile index, and a primitive keeps an equal
    distance against a mesh. Mesh candidates are tested front to back in two passes (module docstring); the
    result is the same as testing every candidate. The result has the dtype of the rays (float32 or float64).
    Raises TypeError for wrong dtypes and ValueError for wrong shapes. Runs on the host; the stages run where
    they run.
    """
    ray_pnt, ray_vec, t_max, valid, dtype = _inputs(ray_pnt, ray_vec, t_max, valid)
    nenv, nray = valid.shape
    prim = stages.primitive_hit(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
    geomid = np.array(prim.geomid, dtype=np.int32)
    t = np.array(prim.t, dtype=dtype)
    t[geomid < 0] = MISS
    normal = np.array(prim.normal, dtype=dtype)
    shading = normal.copy()
    uv = np.array(prim.uv, dtype=dtype)
    face = np.full((nenv, nray), -1, dtype=np.int32)
    tangent = _plane_tangents(scene, geom_xmat, np.where(valid, geomid, -1), shading, nenv)
    if len(scene.tile_instance) and valid.any():
        limit = np.minimum(t_max, t)
        nearest = _nearest_triangles(stages, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, limit, valid)
        if nearest is not None:
            env, ray, instance, distance, hit_face, bary = nearest
            # The triangle limit already keeps every winner nearer than the primitive; this guards a stage
            # that rounds its limit test differently.
            nearer = np.asarray(distance, dtype=dtype) < t[env, ray]
            env, ray, instance = env[nearer], ray[nearer], instance[nearer]
            distance, hit_face, bary = distance[nearer], hit_face[nearer], bary[nearer]
            geom = np.asarray(scene.mesh_geoms)[instance]
            ngeom = len(scene.geom_type)
            rotation = np.asarray(geom_xmat).reshape(nenv, ngeom, 3, 3)[env, geom]
            geometric, smooth, coords, along = _mesh_attributes(scene, rotation, hit_face, bary)
            t[env, ray] = distance
            geomid[env, ray] = geom
            face[env, ray] = hit_face
            normal[env, ray] = geometric
            shading[env, ray] = smooth
            uv[env, ray] = coords
            tangent[env, ray] = along
    found = valid & (geomid >= 0)
    lanes = found[..., None]
    return Hit(
        t=np.where(found, t, dtype.type(MISS)).astype(dtype, copy=False),
        geomid=np.where(found, geomid, -1).astype(np.int32, copy=False),
        normal=np.where(lanes, normal, 0).astype(dtype, copy=False),
        shading=np.where(lanes, shading, 0).astype(dtype, copy=False),
        uv=np.where(lanes, uv, 0).astype(dtype, copy=False),
        face=np.where(found, face, -1).astype(np.int32, copy=False),
        tangent=np.where(lanes, tangent, 0).astype(dtype, copy=False),
    )
