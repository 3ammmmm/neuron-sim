# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/ray.py, src/engine/engine_ray.c (MuJoCo 4.1.0).
# Changes: batched over environments, rays and geoms of one type; a bounding-sphere test first; a ray length
#   limit; the outward normal at the hit and plane coordinates; ties go to the smaller geom id.
"""Nearest hit of batched world rays with the visible analytic primitives, in NumPy (host, "reference" device).

For every ray of a ``(nenv, nray)`` batch and every visible plane, sphere, capsule, ellipsoid, cylinder and box of
the scene, in two levels:

1. Bounding sphere (``geom_rbound``): the ray passes when the line comes within the radius of the geom centre and
   the sphere is not wholly behind the origin. The test is padded by a few float32 ulps so it never rejects a
   true hit; planes always pass.
2. Exact hit in the geom frame with the primitive ray functions. Planes are one-sided (seen only from local +z)
   and a plane half size of 0 is unbounded.

A hit is accepted when both levels pass and ``0 <= t < t_max``. The nearest accepted hit wins; on equal
distances the smaller geom id wins. The outward normal is taken at the local hit point ``q``:

    plane      (0, 0, 1)
    sphere     q / |q|
    ellipsoid  normalize(q / size**2)
    capsule    normalize(q - (0, 0, clip(q.z, -h, h)))
    cylinder   (0, 0, sign(q.z)) when |q.z| - h > |q.xy| - r, else normalize(q.x, q.y, 0)
    box        sign(q_k) e_k for the axis k of the largest |q_k| / size_k (the first such axis)

and rotated to world space. Planes also return ``uv = (q.x, q.y)``, in world units.
"""

import numpy as np

from neuron_sim.primitives.ray_extra.reference import ray_cylinder
from neuron_sim.primitives.ray_prim import reference as _ray_prim
from neuron_sim.render.pathtrace.pathtrace_math.reference import normalize
from neuron_sim.render.pathtrace.pathtrace_primitive_hit.static import PrimitiveHit
from neuron_sim.render.pathtrace.pathtrace_scene.static import MISS
from neuron_sim.types import GeomType

_HIT = {
    GeomType.PLANE: _ray_prim.ray_plane,
    GeomType.SPHERE: _ray_prim.ray_sphere,
    GeomType.CAPSULE: _ray_prim.ray_capsule,
    GeomType.ELLIPSOID: _ray_prim.ray_ellipsoid,
    GeomType.CYLINDER: ray_cylinder,
    GeomType.BOX: _ray_prim.ray_box,
}

# Relative padding of the bounding-sphere test (8 float32 ulps), shared with the kernel.
_PAD = 2.0 ** -20
# Stand-in for the reciprocal of a zero size, shared with the kernel.
_HUGE = 1e30


def _checked(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid):
    """Validate the stage inputs; return ``(dtype, geom_xpos, geom_xmat (nenv, ngeom, 3, 3), ray_pnt, ray_vec,
    t_max (nenv, nray), valid (nenv, nray))`` as arrays (not cast)."""
    ray_pnt, ray_vec = np.asarray(ray_pnt), np.asarray(ray_vec)
    if ray_pnt.ndim != 3 or ray_pnt.shape[-1] != 3 or ray_vec.shape != ray_pnt.shape:
        raise ValueError('pathtrace_primitive_hit: ray_pnt and ray_vec must both have shape (nenv, nray, 3), '
                         f'got {ray_pnt.shape} and {ray_vec.shape}')
    dtype = np.result_type(ray_pnt, ray_vec)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(f'pathtrace_primitive_hit: rays must be float32 or float64, got {dtype}')
    nenv, nray = ray_pnt.shape[:2]
    ngeom = len(scene.geom_type)
    geom_xpos, geom_xmat = np.asarray(geom_xpos), np.asarray(geom_xmat)
    if geom_xpos.shape != (nenv, ngeom, 3):
        raise ValueError(f'pathtrace_primitive_hit: geom_xpos must have shape ({nenv}, {ngeom}, 3), '
                         f'got {geom_xpos.shape}')
    if geom_xmat.shape not in ((nenv, ngeom, 3, 3), (nenv, ngeom, 9)):
        raise ValueError(f'pathtrace_primitive_hit: geom_xmat must have shape ({nenv}, {ngeom}, 3, 3), '
                         f'got {geom_xmat.shape}')
    for name, value in (('geom_xpos', geom_xpos), ('geom_xmat', geom_xmat)):
        if value.dtype.kind != 'f':
            raise TypeError(f'pathtrace_primitive_hit: {name} must be floating, got {value.dtype}')
    t_max, valid = np.asarray(t_max), np.asarray(valid)
    if t_max.dtype.kind not in 'fiu':
        raise TypeError(f'pathtrace_primitive_hit: t_max must be real, got {t_max.dtype}')
    if valid.dtype != np.bool_:
        raise TypeError(f'pathtrace_primitive_hit: valid must be bool, got {valid.dtype}')
    try:
        t_max = np.broadcast_to(t_max, (nenv, nray))
        valid = np.broadcast_to(valid, (nenv, nray))
    except ValueError as error:
        raise ValueError(f'pathtrace_primitive_hit: t_max and valid must have shape ({nenv}, {nray})') from error
    return dtype, geom_xpos, geom_xmat.reshape(nenv, ngeom, 3, 3), ray_pnt, ray_vec, t_max, valid


def _inverse(values):
    """``1 / values`` where positive, a huge stand-in elsewhere (degenerate sizes)."""
    with np.errstate(divide='ignore'):
        return np.where(values > 0, 1 / np.where(values > 0, values, 1), np.asarray(_HUGE, values.dtype))


def _bounded(local_pnt, local_vec, rbound):
    """Level 1: the ray line passes within ``rbound`` of the geom centre (the local origin), not behind the
    origin. Padded by ``_PAD`` relative to the distances involved; a radius <= 0 always passes."""
    unit = normalize(local_vec)
    reach = -np.sum(local_pnt * unit, axis=-1)
    closest = local_pnt + reach[..., None] * unit
    distance2 = np.sum(closest * closest, axis=-1)
    radius = rbound + _PAD * (np.abs(reach) + rbound)
    return (rbound <= 0) | ((distance2 - radius * radius <= 0) & (reach + radius >= 0))


def _local_normal(kind, q, size):
    """Outward normal at the local hit points ``q`` (..., n, 3) of geoms with half sizes ``size`` (n, 3)."""
    if kind == GeomType.PLANE:
        normal = np.zeros_like(q)
        normal[..., 2] = 1
        return normal
    if kind == GeomType.SPHERE:
        return normalize(q)
    if kind == GeomType.ELLIPSOID:
        return normalize(q * _inverse(size * size))
    if kind == GeomType.CAPSULE:
        half = size[:, 1]
        axis = q.copy()
        axis[..., 2] -= np.clip(q[..., 2], -half, half)
        return normalize(axis)
    if kind == GeomType.CYLINDER:
        radius, half = size[:, 0], size[:, 1]
        sign = np.where(q[..., 2] >= 0, 1, -1).astype(q.dtype)
        radial = np.sqrt(q[..., 0] ** 2 + q[..., 1] ** 2)
        cap = np.abs(q[..., 2]) - half > radial - radius
        side = normalize(np.stack((q[..., 0], q[..., 1], np.zeros_like(radial)), axis=-1))
        top = np.stack((np.zeros_like(sign), np.zeros_like(sign), sign), axis=-1)
        return np.where(cap[..., None], top, side)
    if kind == GeomType.BOX:
        scaled = np.abs(q) * _inverse(size)
        axis = np.argmax(scaled, axis=-1)
        value = np.take_along_axis(q, axis[..., None], axis=-1)[..., 0]
        sign = np.where(value >= 0, 1, -1).astype(q.dtype)
        return (np.arange(3) == axis[..., None]) * sign[..., None]
    raise NotImplementedError(f'pathtrace_primitive_hit: geom type {kind}')


def _group(scene, kind, ids, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid, dtype):
    """Accepted distance (inf where none), world normal and uv of every ray against the geoms ``ids``."""
    center = geom_xpos[:, ids].astype(dtype, copy=False)[:, None]
    rotation = geom_xmat[:, ids].astype(dtype, copy=False)
    local_pnt = np.einsum('ergi,egij->ergj', ray_pnt[:, :, None] - center, rotation)
    local_vec = np.einsum('eri,egij->ergj', ray_vec, rotation)
    size = np.asarray(scene.geom_size[ids], dtype=dtype)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        dist = _HIT[kind](size, local_pnt, local_vec)
    accept = np.isfinite(dist) & (dist >= 0) & (dist < t_max[..., None]) & valid[..., None]
    if kind != GeomType.PLANE:
        rbound = np.asarray(scene.model.geom_rbound, dtype=dtype)[ids]
        accept &= _bounded(local_pnt, local_vec, rbound)
    travel = np.where(accept, dist, 0).astype(dtype, copy=False)
    q = local_pnt + travel[..., None] * local_vec
    normal = np.einsum('ergj,egij->ergi', _local_normal(kind, q, size), rotation)
    normal = np.where(accept[..., None], normal, 0).astype(dtype, copy=False)
    uv = np.where(accept[..., None], q[..., :2], 0) if kind == GeomType.PLANE else np.zeros_like(q[..., :2])
    return np.where(accept, dist, np.inf).astype(dtype, copy=False), normal, uv.astype(dtype, copy=False)


def primitive_hit(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid):
    """Nearest accepted hit of every ray with the scene's visible analytic primitives, as a ``PrimitiveHit``.

    scene      the ``pathtrace_scene`` ``Scene`` (its ``primitives``, ``geom_size`` and model ``geom_rbound``).
    geom_xpos  (nenv, ngeom, 3) geom positions; geom_xmat (nenv, ngeom, 3, 3) or (nenv, ngeom, 9) rotations.
    ray_pnt    (nenv, nray, 3) origins; ray_vec (nenv, nray, 3) directions (unit length by convention).
    t_max      (nenv, nray) exclusive limit of the hit distance (``MISS`` for none).
    valid      (nenv, nray) bool; invalid lanes return a miss.

    Returns ``t`` (``MISS`` for a miss), ``geomid`` (int32, -1), ``normal`` (unit, outward, world) and ``uv``
    (planes only) in the dtype of the rays (float32 or float64). Runs on the host for every device.
    """
    dtype, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid = _checked(
        scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
    nenv, nray = valid.shape
    t = np.full((nenv, nray), MISS, dtype=dtype)
    geomid = np.full((nenv, nray), -1, dtype=np.int32)
    normal = np.zeros((nenv, nray, 3), dtype=dtype)
    uv = np.zeros((nenv, nray, 2), dtype=dtype)
    if not scene.primitives or not t.size:
        return PrimitiveHit(t, geomid, normal, uv)
    ray_pnt, ray_vec = ray_pnt.astype(dtype, copy=False), ray_vec.astype(dtype, copy=False)
    t_max = t_max.astype(dtype)
    ids, dists, normals, uvs = [], [], [], []
    for kind, group in scene.primitives:
        dist, group_normal, group_uv = _group(scene, kind, np.asarray(group), geom_xpos, geom_xmat, ray_pnt,
                                              ray_vec, t_max, valid, dtype)
        ids.append(np.asarray(group))
        dists.append(dist)
        normals.append(group_normal)
        uvs.append(group_uv)
    order = np.argsort(np.concatenate(ids), kind='stable')
    geoms = np.concatenate(ids)[order].astype(np.int32)
    dist = np.concatenate(dists, axis=-1)[..., order]
    best = np.argmin(dist, axis=-1)[..., None]
    nearest = np.take_along_axis(dist, best, axis=-1)[..., 0]
    found = np.isfinite(nearest)
    t[found] = nearest[found]
    geomid[found] = geoms[best[..., 0]][found]
    for out, parts in ((normal, normals), (uv, uvs)):
        values = np.concatenate(parts, axis=-2)[..., order, :]
        picked = np.take_along_axis(values, best[..., None], axis=-2)[..., 0, :]
        out[found] = picked[found]
    return PrimitiveHit(t, geomid, normal, uv)
