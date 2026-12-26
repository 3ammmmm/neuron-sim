# Copyright 2016 Svetoslav Kolev
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_box.c (MuJoCo 4.1.0).
# Changes: batched SAT and clipping.
"""Oriented box contact patches and supporting-edge witnesses."""

import numpy as np

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.convex_ccd.narrowphase_box_box.static import BINDING, tables
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.types import Data, Model

__all__ = ['BINDING', 'candidates', 'run']


def _dot(left, right):
    return (left * right).sum(axis=-1)


def _mv(matrix, vector):
    return _dot(matrix, vector[..., None, :])


def _sat(rot, pos21, pos12, size1, size2, limit):
    rows = np.arange(len(rot))
    transpose = rot.swapaxes(-1, -2)
    face_sep = np.concatenate((abs(pos21) - size1 - _mv(abs(rot), size2),
                               abs(pos12) - size2 - _mv(abs(transpose), size1)), axis=1)
    face = face_sep.argmax(axis=1)
    sep_face = face_sep[rows, face]
    code, best = face.copy(), sep_face.copy()
    hit = best <= limit
    normal = np.zeros_like(pos21)
    pareps = 1e-7 if rot.dtype == np.float32 else 1e-16
    basis = np.eye(3, dtype=rot.dtype)
    for first in range(3):
        for second in range(3):
            cross = np.cross(basis[first], rot[:, :, second])
            norm2 = _dot(cross, cross)
            axis = cross * (1 / np.sqrt(np.where(norm2 < pareps, 1, norm2)))[:, None]
            local = _mv(transpose, axis)
            local[:, second] = 0
            sep = abs(_dot(pos21, axis)) - _dot(abs(axis), size1) - _dot(abs(local), size2)
            hit &= (norm2 < pareps) | (sep <= limit)
            wins = (norm2 >= pareps) & (sep - 1e-6 * abs(sep) > best)
            code = np.where(wins, 6 + 3 * first + second, code)
            best = np.where(wins, sep, best)
            normal = np.where(wins[:, None], axis, normal)
    face_normal = np.where((face < 3)[:, None], basis[face % 3], transpose[rows, face % 3])
    alias = (abs(_dot(normal, face_normal)) > .99) & (best < sep_face + .05 * abs(sep_face) + 1e-15)
    normal = np.where((_dot(normal, pos21) < 0)[:, None], -normal, normal)
    return hit, np.where(alias, face, code), normal


def _support(axis, size, along):
    coords = np.arange(3)
    support = np.where(axis >= 0, size, -size) * (coords != along[:, None])
    ambig = (abs(axis) < (1e-5 if axis.dtype == np.float32 else 1e-9)) & (coords != along[:, None])
    return support, np.where(ambig, -support, support)


def _edge(rot, pos21, size1, size2, code, normal):
    rows = np.arange(len(rot))
    first, second = (code - 6) // 3, (code - 6) % 3
    direction = rot[rows, :, second]
    cosine = direction[rows, first]
    denom = 1 - cosine**2
    best = np.full(len(rows), np.inf, dtype=rot.dtype)
    midpoint, distance = np.zeros_like(pos21), np.zeros_like(best)
    for corner1 in _support(normal, size1, first):
        for opposite in _support(_mv(rot.swapaxes(-1, -2), normal), size2, second):
            corner2 = pos21 - _mv(rot, opposite)
            delta = corner2 - corner1
            proj1, proj2 = delta[rows, first], _dot(direction, delta)
            param1 = np.where(denom < 1e-15, 0, (proj1 - cosine * proj2) / np.maximum(denom, 1e-15))
            param1 = np.clip(param1, -size1[first], size1[first])
            param2 = np.clip(cosine * param1 - proj2, -size2[second], size2[second])
            point1 = corner1.copy()
            point1[rows, first] += np.clip(proj1 + cosine * param2, -size1[first], size1[first])
            point2 = corner2 + param2[:, None] * direction
            gap = point2 - point1
            norm2 = _dot(gap, gap)
            closer = norm2 < best
            midpoint[closer] = .5 * (point1[closer] + point2[closer])
            distance[closer] = _dot(gap[closer], normal[closer])
            best = np.minimum(best, norm2)
    return midpoint, distance


def _clip(poly, coord, sign, limit, count):
    rows = np.arange(len(poly))[:, None]
    index = np.arange(poly.shape[1])
    nxt = np.where(index + 1 < count[:, None], index + 1, 0)
    depth = sign * poly[..., coord] - limit[:, None]
    other = depth[rows, nxt]
    crossing = ((depth < 0) & (other > 0)) | ((depth > 0) & (other < 0))
    fraction = np.divide(depth, depth - other, out=np.zeros_like(depth), where=crossing)
    split = poly + fraction[..., None] * (poly[rows, nxt] - poly)
    keep = np.stack((depth <= 0, crossing), axis=2) & (index < count[:, None])[..., None]
    keep = keep.reshape(len(poly), -1)
    order = np.argsort(~keep, kind='stable', axis=1)[:, :poly.shape[1]]
    points = np.stack((poly, split), axis=2).reshape(len(poly), -1, 3)
    return points[rows, order], keep.sum(axis=1)


def _face(rot, center, refsize, incsize, face, margin, width):
    rows = np.arange(len(rot))
    sign = np.where(center[rows, face] >= 0, 1, -1).astype(rot.dtype)
    incident = abs(rot[rows, face]).argmax(axis=1)
    incsign = np.where(sign * rot[rows, face, incident] > 0, -1, 1).astype(rot.dtype)
    cyclic = (face[:, None] + [1, 2, 0]) % 3
    axes = rot[rows[:, None], cyclic] * incsize[:, None, :]
    base = center[rows[:, None], cyclic] + incsign[:, None] * axes[rows, :, incident]
    delta_u, delta_v = axes[rows, :, (incident + 1) % 3], axes[rows, :, (incident + 2) % 3]
    base[:, 2] = sign * base[:, 2] - refsize[rows, face]
    delta_u[:, 2] *= sign
    delta_v[:, 2] *= sign
    poly = np.zeros((len(rot), width, 3), dtype=rot.dtype)
    poly[:, :4] = np.stack((base + delta_u + delta_v, base - delta_u + delta_v,
                             base - delta_u - delta_v, base + delta_u - delta_v), axis=1)
    count = np.full(len(rot), 4)
    extents = refsize[rows[:, None], cyclic]
    for coord in (0, 1):
        for side in (1, -1):
            poly, count = _clip(poly, coord, side, extents[:, coord], count)
    dupe2 = (1e-10 if rot.dtype == np.float32 else 1e-14) * _dot(extents[:, :2], extents[:, :2])
    valid = (np.arange(width) < count[:, None]) & (poly[..., 2] <= margin)
    for point in range(1, width):
        diff = poly[:, :point, :2] - poly[:, point:point+1, :2]
        valid[:, point] &= ~np.any(valid[:, :point] & (_dot(diff, diff) < dupe2[:, None]), axis=1)
    order = np.argsort(~valid, axis=1, kind='stable')
    poly = poly[rows[:, None], order]
    distance = poly[..., 2].copy()
    poly[..., 2] = sign[:, None] * (extents[:, 2, None] + .5 * distance)
    pos = np.take_along_axis(poly, np.argsort(cyclic)[:, None, :], axis=2)
    return valid[rows[:, None], order], distance, pos, sign


def candidates(m: Model, d: Data) -> Data:
    pairs = tables(m.cast(d.dtype))
    if pairs is None:
        return d
    distances, positions, frames = d.cand_dist.copy(), d.cand_pos.copy(), d.cand_frame.copy()
    for slots, first, second, size1, size2, margin, include in pairs:
        mat1, mat2 = d.geom_xmat[:, first], d.geom_xmat[:, second]
        pos1, pos2 = d.geom_xpos[:, first], d.geom_xpos[:, second]
        rot = np.einsum('eki,ekj->eij', mat1, mat2)
        pos21 = _mv(mat1.swapaxes(-1, -2), pos2 - pos1)
        pos12 = _mv(mat2.swapaxes(-1, -2), pos1 - pos2)
        limit = margin + (1e-6 if d.dtype == np.float32 else 1e-13) * (size1.sum() + size2.sum())
        hit, code, axis = _sat(rot, pos21, pos12, size1, size2, limit)
        dist, pos, frame = distances[:, slots], positions[:, slots], frames[:, slots]
        inactive = max(CONTACT_INACTIVE_DIST, include)
        dist[:], pos[:], frame[:] = inactive, 0, 0
        edge = np.flatnonzero(hit & (code >= 6))
        if len(edge):
            mid, depth = _edge(rot[edge], pos21[edge], size1, size2, code[edge], axis[edge])
            keep = depth <= limit
            edge = edge[keep]
            dist[edge, 0] = depth[keep]
            pos[edge, 0] = pos1[edge] + _mv(mat1[edge], mid[keep])
            frame[edge, 0] = _math.make_frame(_mv(mat1[edge], axis[edge]))
        rows = np.flatnonzero(hit & (code < 6))
        if len(rows):
            ref1 = (code[rows] < 3)[:, None]
            face = code[rows] % 3
            mat = np.where(ref1[..., None], mat1[rows], mat2[rows])
            valid, depth, local, sign = _face(
                np.where(ref1[..., None], rot[rows], rot[rows].swapaxes(-1, -2)),
                np.where(ref1, pos21[rows], pos12[rows]), np.where(ref1, size1, size2),
                np.where(ref1, size2, size1), face, margin, dist.shape[1])
            normal = mat[np.arange(len(rows)), :, face] * np.where(ref1, sign[:, None], -sign[:, None])
            world = np.where(ref1, pos1[rows], pos2[rows])[:, None] + _mv(mat[:, None], local)
            dist[rows] = np.where(valid, depth, inactive)
            pos[rows] = np.where(valid[..., None], world, 0)
            frame[rows] = np.where(valid[..., None, None], _math.make_frame(normal)[:, None], 0)
    return d.replace(cand_dist=distances, cand_pos=positions, cand_frame=frames)


def run(m: Model, d: Data) -> Data:
    model = m.cast(d.dtype)
    result = candidates(model, d)
    return d if result is d else _contact_compact.compact(model, result)
