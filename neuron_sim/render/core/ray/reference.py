# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/ray.py, src/engine/engine_ray.c (MuJoCo 4.1.0).
# Changes: batched rays, cylinder and heightfield; batched mj_ray and mj_rayHfield base.
"""Nearest visible geometry for environment-first world-space rays."""

import numpy as np

from neuron_sim.runtime.layout_render import RayOptions
from neuron_sim.render.core.ray.static import BINDING as BINDING
from neuron_sim.render.core.ray.static import groups
from neuron_sim.primitives.ray_prim import reference as _ray_prim
from neuron_sim.primitives.ray_extra.reference import ray_cylinder, ray_hfield
from neuron_sim.primitives.ray_mesh.reference import ray_mesh
from neuron_sim.types import GeomType

_RAY_FUNC = {
    GeomType.PLANE: _ray_prim.ray_plane,
    GeomType.SPHERE: _ray_prim.ray_sphere,
    GeomType.CAPSULE: _ray_prim.ray_capsule,
    GeomType.ELLIPSOID: _ray_prim.ray_ellipsoid,
    GeomType.CYLINDER: ray_cylinder,
    GeomType.BOX: _ray_prim.ray_box,
}


def ray_geom(size, pnt, vec, geomtype):
    """Local primitive intersection, returning t or -1 in ray precision."""
    if geomtype not in _RAY_FUNC:
        raise NotImplementedError(f"ray_geom: geom type {geomtype}")
    dist = _RAY_FUNC[geomtype](size, pnt, vec)
    return np.where(np.isfinite(dist) & (dist >= 0), dist, -1)


def _hfield_base(size, position, rotation, pnt, local_vec):
    """mj_rayHfield centers the base in world space before mapping the ray."""
    half_depth = size[3] * 0.5
    center = position - rotation[..., :, 2] * half_depth
    base_pnt = np.einsum("ergi,ergij->ergj", pnt[:, :, None] - center, rotation)
    base_size = np.array([size[0], size[1], half_depth], dtype=pnt.dtype)
    dist = _ray_prim.ray_box(base_size, base_pnt, local_vec)
    return np.where(dist >= 0, dist, np.inf)


def _rebase_float32(pnt, vec, position, radius):
    """Use the coarse center distance only to place a safe world-space origin."""
    norm = np.sqrt(np.sum(vec * vec, axis=-1))
    projection = np.sum((position - pnt) * vec, axis=-1) / norm
    padding = 8 * np.finfo(np.float32).eps * (np.abs(projection) + radius)
    advance = np.maximum(projection - radius, 0)
    shift = np.where(radius > 0, np.maximum(advance - padding, 0) / norm, 0)
    return pnt + shift[..., None] * vec, shift


def ray(m, d, pnt, vec, geomgroup=None, flg_static=True, bodyexclude=-1):
    """Return (t, geomid), both (nenv,nray), with -1 for misses.

    (3,) broadcasts one ray to all environments; (nenv,3) supplies one per
    environment. These two forms return (nenv,). Directions need not be unit.
    Only float32 rebases origins to avoid cancellation. Float64 uses the
    original ray like mj_ray so rounding does not change candidate order.
    """
    pnt, vec = np.broadcast_arrays(pnt, vec)
    dtype = np.result_type(pnt, vec)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("ray inputs must be float32 or float64")
    if pnt.ndim not in (1, 2, 3) or pnt.shape[-1] != 3:
        raise ValueError("ray inputs must have shape (3,), (nenv,3) or (nenv,nray,3)")
    single = pnt.ndim < 3
    if single:
        pnt, vec = pnt.reshape(-1, 1, 3), vec.reshape(-1, 1, 3)
    pnt, vec = (np.broadcast_to(value, (d.nenv, *value.shape[1:])) for value in (pnt, vec))
    if np.any(np.linalg.norm(vec, axis=-1) < 1e-15):
        raise ValueError("ray: vector length is too small")
    exclude = int(bodyexclude) if np.ndim(bodyexclude) == 0 else tuple(bodyexclude)
    options = RayOptions(bool(flg_static), exclude, None if geomgroup is None else tuple(geomgroup))
    distances, order = _candidates(m.cast(dtype), d, pnt, vec, options)
    if m.ngeom:
        if dtype == np.float32:
            nearest = order.min(axis=-1, keepdims=True)
            order = np.where(order == nearest, distances, np.inf)
        geomid = np.argmin(order, axis=-1).astype(np.int32)
        dist = np.take_along_axis(distances, geomid[..., None], axis=-1)[..., 0]
        hit = np.isfinite(dist)
        dist, geomid = np.where(hit, dist, -1), np.where(hit, geomid, -1)
    else:
        dist = np.full(pnt.shape[:-1], -1, dtype=dtype)
        geomid = np.full(pnt.shape[:-1], -1, dtype=np.int32)
    return (dist[:, 0], geomid[:, 0]) if single else (dist, geomid)


def _candidates(m, d, pnt, vec, options):
    """Project contacts onto the ray before adding a potentially much larger shift to t."""
    dtype = np.result_type(pnt, vec)
    table = groups(m, options)
    distances = np.full((*pnt.shape[:-1], m.ngeom), np.inf, dtype=dtype)
    order = np.full_like(distances, np.inf) if dtype == np.float32 else distances
    direction = vec
    if dtype == np.float32:
        axial = np.count_nonzero(vec, axis=-1, keepdims=True) == 1
        scale = np.where(axial, np.max(np.abs(vec), axis=-1, keepdims=True), 1)
        direction = vec / scale
    for geom_type, ids, resource in table:
        position = d.geom_xpos[:, None, ids].astype(dtype, copy=False)
        origin = pnt[:, :, None]
        local_vec = vec[:, :, None]
        if dtype == np.float32:
            origin, shift = _rebase_float32(origin, local_vec, position, m.geom_rbound[ids])
        local_pnt = origin - position
        if dtype == np.float32 or geom_type != GeomType.SPHERE:
            rotation = d.geom_xmat[:, None, ids].astype(dtype, copy=False)
            local_pnt = np.einsum("ergi,ergij->ergj", local_pnt, rotation)
            local_vec = np.einsum("eri,ergij->ergj", direction, rotation)
        if geom_type == GeomType.MESH:
            dist = ray_mesh(m, resource, local_pnt, local_vec)
        elif geom_type == GeomType.HFIELD:
            size = m.hfield_size[resource]
            dist = ray_hfield(m, resource, size, local_pnt, local_vec)
            if dtype == np.float64:
                base = _hfield_base(size, position, rotation, pnt, local_vec)
                below = local_pnt[..., 2] < -size[3]
                dist = np.where(below & np.isfinite(base), base, np.minimum(dist, base))
        else:
            dist = _RAY_FUNC[geom_type](m.geom_size[ids], local_pnt, local_vec)
        hit = np.isfinite(dist) & (dist >= 0)
        if dtype == np.float32:
            contact = local_pnt + np.where(hit, dist, 0)[..., None] * local_vec
            center = np.sum(position * direction[:, :, None], axis=-1)
            order[..., ids] = np.where(hit, center + np.sum(contact * local_vec, axis=-1), np.inf)
            dist = dist / scale + shift
        distances[..., ids] = np.where(hit, dist, np.asarray(np.inf, dtype=dtype))
    return distances, order


def run(m, d):
    """Replace only ray outputs; never mutate input Data arrays."""
    dist, geomid = ray(m, d, d.ray_pnt, d.ray_vec)
    return d.replace(ray_dist=dist, ray_geomid=geomid)
