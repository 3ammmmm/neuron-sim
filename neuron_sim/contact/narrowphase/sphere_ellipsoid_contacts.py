# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched ellipsoid support; fixed-size batched simplices.
"""Native CCD for a sphere (first geom) and an ellipsoid (second geom)."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.types import DisableBit

OPERATOR = Operator(
    name="sphere_ellipsoid_contacts",
    summary="One separated-pair contact of a sphere against an ellipsoid from a batched GJK distance query.",
    reference=("contacts",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def _divide(num, den):
    return num / np.where(den != 0, den, 1)


def _closest(vertices, count):
    """Project onto the closest admissible face of a simplex of dimension 0..3."""
    rows = np.arange(len(count))
    best = np.full(len(rows), np.inf, dtype=vertices.dtype)
    point = np.zeros_like(vertices[:, 0])
    keep = np.zeros(vertices.shape[:2], dtype=bool)

    def consider(indices, projected, valid):
        nonlocal best, point, keep
        norm2 = _dot(projected, projected)
        select = valid & (count > max(indices)) & (norm2 <= best)
        best = np.where(select, norm2, best)
        point = np.where(select[:, None], projected, point)
        keep[select] = False
        for index in indices:
            keep[select, index] = True

    for last in range(4):
        end = vertices[:, last]
        consider((last,), end, True)
        for first in range(last):
            start = vertices[:, first]
            edge = start - end
            fraction = _divide(-_dot(end, edge), _dot(edge, edge))
            consider((first, last), end + fraction[:, None] * edge, (fraction > 0) & (fraction < 1))
            for middle in range(first + 1, last):
                mid = vertices[:, middle]
                normal = np.cross(end - mid, mid - start)
                plane = normal * _divide(_dot(normal, mid), _dot(normal, normal))[:, None]
                axis = np.argmax(np.abs(normal), axis=-1)
                sides = [np.cross(left - plane, right - plane)[rows, axis]
                         for left, right in ((start, mid), (mid, end), (end, start))]
                inside = (np.min(sides, axis=0) > 0) | (np.max(sides, axis=0) < 0)
                consider((first, middle, last), plane, inside)
    first, second, third, fourth = vertices.transpose(1, 0, 2)
    cofactors = np.stack((-_dot(second, np.cross(third, fourth)), _dot(first, np.cross(third, fourth)),
                          -_dot(first, np.cross(second, fourth)), _dot(first, np.cross(second, third))))
    inside = (np.min(cofactors, axis=0) > 0) | (np.max(cofactors, axis=0) < 0)
    consider((0, 1, 2, 3), np.zeros_like(point), inside)
    order = np.argsort(~keep, axis=1, stable=True)
    return point, vertices[rows[:, None], order], keep.sum(axis=1)


def contacts(radius, size, sphere_pos, ellipsoid_pos, ellipsoid_mat, opt, margin=0):
    """Return (valid, dist, pos, frame), one uncompressed slot per world pose.

    The GJK query shrinks the sphere to its center. For a valid slot, dist
    excludes margin, pos is the surface midpoint, and frame[0] (per pose)
    points from sphere to ellipsoid. Only valid slots carry contact data.
    Queries requiring EPA or the non-native libccd path are not supported.
    """
    *result, deep = _contacts(radius, size, sphere_pos, ellipsoid_pos, ellipsoid_mat, opt, margin)
    if np.any(deep):
        raise NotImplementedError("sphere center inside or within CCD tolerance of ellipsoid: EPA required")
    return tuple(result)


def _contacts(radius, size, sphere_pos, ellipsoid_pos, ellipsoid_mat, opt, margin=0):
    """contacts() plus a fifth mask of the poses that need EPA; those poses are returned invalid."""
    if opt.disableflags & DisableBit.NATIVECCD:
        raise NotImplementedError("libccd sphere–ellipsoid")
    dtype = sphere_pos.dtype
    size = np.asarray(size, dtype=dtype)
    radius, margin = dtype.type(radius), dtype.type(margin)
    offset = sphere_pos - ellipsoid_pos
    batch = len(offset)
    rows = np.arange(batch)
    vertices = np.zeros((batch, 4, 3), dtype=dtype)
    count = np.zeros(batch, dtype=int)
    current = np.where((_math.norm(offset) < 1e-15)[:, None], np.eye(3, dtype=dtype)[0], offset)
    active = np.ones(batch, dtype=bool)
    separated = np.zeros_like(active)
    for iteration in range(opt.ccd_iterations):
        length = _math.norm(current)
        direction = current * _divide(1, length)[:, None]
        scaled = size * np.vecmat(direction, ellipsoid_mat)
        norm = _math.norm(scaled)
        local = scaled * (_divide(1, norm)[:, None] * size)
        local = np.where((norm < 1e-15)[:, None], size * np.eye(3, dtype=dtype)[0], local)
        support = sphere_pos - (ellipsoid_pos + np.matvec(ellipsoid_mat, local))
        lower = _dot(current, support)
        separated |= active & (lower > 0) & (lower >= (radius + margin) * length)
        active &= ~separated & ((count == 0) | (_dot(current, current - support) >= 0.5 * opt.ccd_tolerance**2))
        if not active.any():
            break
        vertices[rows, np.minimum(count, 3)] = support
        point, vertices, count = _closest(vertices, np.minimum(count + 1, 4))
        current = np.where(active[:, None], point, current)
        next_length = _math.norm(current)
        active &= (next_length >= 1e-15) & ((iteration == 0) | (np.abs(next_length - length) >= 1e-15))
    outward, length = _math.normalize_with_norm(current)
    deep = ~separated & (length <= opt.ccd_tolerance)
    dist = length - radius
    valid = ~separated & ~deep & (dist < margin)
    pos = sphere_pos - (0.5 * (length + radius))[:, None] * outward
    return valid, dist, pos, _math.make_frame(-outward), deep
