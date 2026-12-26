# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_ray.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, batched local rays, static DDA.
"""Local-frame cylinder and solid heightfield hits; misses return +inf.

Inputs have vector tail axes and broadcastable leading environment/ray axes.
The returned nonnegative t satisfies pnt + t*vec; vec need not be normalized.
The caller handles geom poses. Precision follows pnt and vec, not model data.
"""

import numpy as np

from neuron_sim.primitives.ray_extra.static import CELL_CORNERS
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.primitives.ray_mesh.reference import ray_triangle


def ray_cylinder(size, pnt, vec):
    """Intersect radius size[...,0], half-height size[...,1] in local Z."""
    dtype = np.result_type(pnt, vec)
    pnt, vec = np.broadcast_arrays(pnt, vec)
    size = np.asarray(size, dtype=dtype)
    radius, height = size[..., 0], size[..., 1]
    coef_a = np.sum(vec[..., :2] ** 2, axis=-1)
    coef_b = np.sum(vec[..., :2] * pnt[..., :2], axis=-1)
    coef_c = np.sum(pnt[..., :2] ** 2, axis=-1) - radius ** 2
    det = coef_b ** 2 - coef_a * coef_c
    root = np.sqrt(np.maximum(det, 0))
    denom = np.where(coef_a >= 1e-15, coef_a, np.asarray(1, dtype=dtype))
    near, far = (-coef_b - root) / denom, (-coef_b + root) / denom
    side = np.where(near >= 0, near, far)
    valid = (det >= 0) & (coef_a >= 1e-15) & (side >= 0)
    valid &= np.abs(pnt[..., 2] + side * vec[..., 2]) <= height
    dist = np.where(valid, side, np.asarray(np.inf, dtype=dtype))
    axial = np.abs(vec[..., 2]) > 1e-15
    denom = np.where(axial, vec[..., 2], np.asarray(1, dtype=dtype))
    for sign in (-1, 1):
        cap = (sign * height - pnt[..., 2]) / denom
        pos = pnt[..., :2] + cap[..., None] * vec[..., :2]
        valid = axial & (cap >= 0) & (np.sum(pos ** 2, axis=-1) <= radius ** 2)
        dist = np.minimum(dist, np.where(valid, cap, np.asarray(np.inf, dtype=dtype)))
    return dist


def _box_faces(lower, upper, pnt, vec):
    faces = []
    for axis in range(3):
        moving = np.abs(vec[..., axis]) > 1e-15
        denom = np.where(moving, vec[..., axis], np.asarray(1, dtype=pnt.dtype))
        for bound in (lower[..., axis], upper[..., axis]):
            dist = (bound - pnt[..., axis]) / denom
            pos = pnt + dist[..., None] * vec
            valid = moving & (dist >= 0)
            for other in range(3):
                if other != axis:
                    valid &= (pos[..., other] >= lower[..., other]) & (pos[..., other] <= upper[..., other])
            faces.append(np.where(valid, dist, np.asarray(np.inf, dtype=pnt.dtype)))
    return np.stack(faces, axis=-1)


def ray_hfield(m, hfield_id, size, pnt, vec):
    """Solid heightfield, including C's base box and interpolated perimeter.

    size is (...,4): X/Y half-extents, elevation scale, base depth. Model
    hfield arrays have no environment axis; hfield_id is a static scalar.
    Exactly nrow+ncol DDA iterations use four gathers and two triangles each.
    Like mj_rayHfield, the base box includes its z=0 face even below terrain.
    """
    if hfield_id < 0 or hfield_id >= m.nhfield:
        raise IndexError("hfield_id out of range")
    dtype = np.result_type(pnt, vec)
    size = np.asarray(size, dtype=dtype)
    shape = np.broadcast_shapes(np.shape(pnt)[:-1], np.shape(vec)[:-1], size.shape[:-1])
    pnt, vec = (np.broadcast_to(np.asarray(value, dtype=dtype), (*shape, 3)) for value in (pnt, vec))
    size = np.broadcast_to(size, (*shape, 4))
    nrow, ncol = int(m.hfield_nrow[hfield_id]), int(m.hfield_ncol[hfield_id])
    adr = int(m.hfield_adr[hfield_id])
    data = np.asarray(m.hfield_data[adr:adr + nrow * ncol], dtype=dtype)
    data = np.broadcast_to(data, (*shape, data.size))
    zero = np.zeros(shape, dtype=dtype)
    lower = np.stack((-size[..., 0], -size[..., 1], -size[..., 3]), axis=-1)
    upper = np.stack((size[..., 0], size[..., 1], zero), axis=-1)
    dist = np.min(_box_faces(lower, upper, pnt, vec), axis=-1)
    if nrow < 2 or ncol < 2:
        return dist
    lower = np.stack((-size[..., 0], -size[..., 1], zero), axis=-1)
    upper = size[..., :3]
    faces = _box_faces(lower, upper, pnt, vec)
    spacing = 2 * size[..., :2] / np.asarray((ncol - 1, nrow - 1), dtype=dtype)
    for face in range(4):
        axis, along = face // 2, 1 - face // 2
        hit = np.where(np.isfinite(faces[..., face]), faces[..., face], zero)
        pos = pnt + hit[..., None] * vec
        coord = (pos[..., along] + size[..., along]) / spacing[..., along]
        count = nrow if axis == 0 else ncol
        cell = np.clip(np.floor(coord), 0, count - 2).astype(np.int32)
        stride = ncol if axis == 0 else 1
        offset = (ncol - 1 if axis == 0 else (nrow - 1) * ncol) if face % 2 else 0
        index = cell * stride + offset
        height0 = np.take_along_axis(data, index[..., None], axis=-1)[..., 0]
        height1 = np.take_along_axis(data, (index + stride)[..., None], axis=-1)[..., 0]
        fraction = coord - cell.astype(dtype)
        height = size[..., 2] * (height0 * (1 - fraction) + height1 * fraction)
        dist = np.minimum(dist, np.where(pos[..., 2] < height, faces[..., face], np.asarray(np.inf, dtype=dtype)))

    moving = np.abs(vec) > 1e-15
    denom = np.where(moving, vec, np.asarray(1, dtype=dtype))
    times0, times1 = (lower - pnt) / denom, (upper - pnt) / denom
    inside = (pnt >= lower) & (pnt <= upper)
    entry = np.max(np.where(moving, np.minimum(times0, times1), -np.inf), axis=-1)
    leave = np.min(np.where(moving, np.maximum(times0, times1), np.inf), axis=-1)
    entry = np.maximum(entry, 0)
    done = (entry > leave) | np.any(~moving & ~inside, axis=-1) | ~np.any(moving, axis=-1)
    entry = np.where(done, zero, entry)
    entry_xy = pnt[..., :2] + entry[..., None] * vec[..., :2]
    grid = (entry_xy + size[..., :2]) / spacing
    limits = np.asarray((ncol - 2, nrow - 2), dtype=np.int32)
    cell = np.clip(np.floor(grid), 0, limits).astype(np.int32)
    cell_lower = cell.astype(dtype) * spacing - size[..., :2]
    cell = np.clip(cell - (entry_xy < cell_lower), 0, limits)
    cell_upper = (cell + 1).astype(dtype) * spacing - size[..., :2]
    cell = np.clip(cell + (entry_xy > cell_upper), 0, limits)
    step = np.sign(vec[..., :2]).astype(np.int32)
    basis = np.stack(_math.orthogonals(_math.normalize(vec)), axis=-1)
    for _ in range(nrow + ncol):
        corners = cell[..., None, :] + CELL_CORNERS
        index = corners[..., 1] * ncol + corners[..., 0]
        heights = np.take_along_axis(data, index, axis=-1) * size[..., None, 2]
        xy = corners.astype(dtype) * spacing[..., None, :] - size[..., None, :2]
        vert = np.concatenate((xy, heights[..., None]), axis=-1)
        first = ray_triangle(vert[..., 0, :], vert[..., 1, :], vert[..., 2, :], pnt, vec, basis)
        second = ray_triangle(vert[..., 0, :], vert[..., 2, :], vert[..., 3, :], pnt, vec, basis)
        hit = np.minimum(first, second)
        dist = np.where(done, dist, np.minimum(dist, hit))
        done |= np.isfinite(hit)
        boundary = (cell + (step > 0)).astype(dtype) * spacing - size[..., :2]
        crossing = (boundary - pnt[..., :2]) / denom[..., :2]
        crossing = np.where(moving[..., :2], crossing, np.asarray(np.inf, dtype=dtype))
        next_time = np.min(crossing, axis=-1)
        advance = crossing <= next_time[..., None]
        next_cell = cell + np.where(advance, step, 0)
        done |= (next_time > leave) | np.any((next_cell < 0) | (next_cell > limits), axis=-1)
        cell = np.where(done[..., None], cell, np.clip(next_cell, 0, limits))
    return dist
