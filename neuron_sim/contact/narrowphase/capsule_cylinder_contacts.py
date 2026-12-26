# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched support maps; batched simplex and EPA.
"""Pair-local capsule to cylinder witness sets, independent of candidate capacity."""

from itertools import combinations

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.contact.narrowphase.native_cylinder_pair import reference as _native_cylinder_pair
from neuron_sim.types import DisableBit

OPERATOR = Operator(
    name="capsule_cylinder_contacts",
    summary="Pair-local capsule to cylinder contacts from the native and the non-native convex paths.",
    reference=("capsule_cylinder_contacts",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def _scale(vec, scalar):
    return vec * scalar[..., None]


def _choose(mask, yes, no):
    return np.where(mask[..., None], yes, no)


def _divide(value, denominator):
    return value / np.where(denominator != 0, denominator, 1)


def _mv(mat, vec):
    return np.sum(mat * vec[..., None, :], axis=-1)


def _support(poses, sizes, direction, radius, margin, legacy=False):
    cap, capmat, cyl, cylmat = poses
    local = _mv(capmat.swapaxes(-1, -2), direction)
    sign = np.sign if legacy else lambda value: np.where(value >= 0, np.ones_like(value), -1)
    first = local * radius
    first[:, 2] += sign(local[:, 2]) * sizes[0][1]
    if legacy:
        first = cap + _mv(capmat, first + local * (.5 * margin))
    else:
        first = cap + _mv(capmat, first) + direction * (.5 * margin)
    local = _mv(cylmat.swapaxes(-1, -2), -direction)
    radial = np.linalg.norm(local[:, :2], axis=-1)
    second = local.copy()
    if legacy:
        second[:, :2] = _choose(radial > 1e-15, _divide(local[:, :2], radial[:, None]) * sizes[1][0], 0)
    else:
        second[:, :2] = _scale(local[:, :2], np.where(radial >= 1e-15, _divide(sizes[1][0], radial), 0))
    side = sign(local[:, 2])
    second[:, 2] = sizes[1][1] * side
    if legacy:
        second = cyl + _mv(cylmat, second + local * (.5 * margin))
    else:
        second = cyl + _mv(cylmat, second) - direction * (.5 * margin)
    return np.concatenate((first, second, side[:, None]), axis=-1)


def _diff(points):
    return points[..., :3] - points[..., 3:6]


def _triangle(first, second, third):
    edge, side = second - first, third - first
    normal = np.cross(third - second, edge)
    square = _dot(normal, normal)
    point = _scale(normal, _divide(_dot(normal, second), square))
    offset = point - first
    weight2 = _divide(_dot(np.cross(side, offset), normal), square)
    weight3 = _divide(_dot(np.cross(offset, edge), normal), square)
    return point, (1 - weight2 - weight3, weight2, weight3), square != 0


def _closest(vertices, count):
    """Closest simplex face and its barycentric weights, packed in vertex order."""
    points = _diff(vertices)
    closest = points[:, 0].copy()
    best = _dot(closest, closest)
    weights = np.zeros(vertices.shape[:2], dtype=vertices.dtype)
    weights[:, 0] = 1
    for width in range(1, 5):
        for indices in combinations(range(4), width):
            face = points[:, indices]
            inside = count > indices[-1]
            if width == 1:
                point, bary = face[:, 0], (np.ones_like(best),)
            elif width == 2:
                edge = face[:, 1] - face[:, 0]
                param = _divide(-_dot(face[:, 1], edge), _dot(edge, edge))
                point = face[:, 1] + _scale(edge, param)
                bary = (-param, 1 + param)
            elif width == 3:
                point, bary, valid = _triangle(*face.transpose(1, 0, 2))
                inside &= valid
            else:
                first, second, third = (face[:, :3] - face[:, 3:4]).transpose(1, 0, 2)
                offset = -face[:, 3]
                volume = _dot(first, np.cross(second, third))
                bary = tuple(_divide(value, volume) for value in (
                    _dot(offset, np.cross(second, third)), _dot(first, np.cross(offset, third)),
                    _dot(first, np.cross(second, offset))))
                bary += (1 - sum(bary),)
                inside &= volume != 0
                point = np.zeros_like(closest)
            new_dist = _dot(point, point)
            win = inside & np.logical_and.reduce([weight > 0 for weight in bary]) & (new_dist < best)
            closest = _choose(win, point, closest)
            best = np.where(win, new_dist, best)
            weights[win] = 0
            for index, weight in zip(indices, bary, strict=True):
                weights[:, index] = np.where(win, weight, weights[:, index])
    return closest, weights


def _gjk(poses, sizes, radius, margin, tolerance, iterations, cutoff):
    cap, _, cyl, _ = poses
    direction = cap - cyl
    direction = _choose(np.linalg.norm(direction, axis=-1) < 1e-15, np.eye(3, dtype=cap.dtype)[0], direction)
    rows = np.arange(len(cap))
    count = np.zeros(len(cap), dtype=int)
    vertices = np.zeros((len(cap), 4, 7), dtype=cap.dtype)
    weights = np.zeros_like(vertices[..., 0])
    done = np.zeros_like(count, dtype=bool)
    separated = done.copy()
    positive_lower = done.copy()
    for step in range(iterations):
        length = np.linalg.norm(direction, axis=-1)
        support = _support(poses, sizes, -_scale(direction, _divide(1, length)), radius, margin)
        vertex = _diff(support)
        lower = _dot(direction, vertex)
        positive_lower |= ~done & (lower > 0)
        separated |= ~done & (lower > 0) & (lower >= cutoff * length)
        done |= separated
        if step:
            done |= _dot(direction, direction - vertex) < .5 * tolerance**2
        if done.all():
            break
        slot = np.minimum(count, 3)
        vertices[rows, slot] = _choose(~done, support, vertices[rows, slot])
        point, bary = _closest(vertices, np.minimum(count + 1, 4))
        weights = _choose(~done, bary, weights)
        order = np.argsort(weights == 0, axis=1, stable=True)
        vertices = vertices[rows[:, None], order]
        weights = weights[rows[:, None], order]
        count = (weights != 0).sum(axis=1)
        direction = _choose(done | ((count == 4) & positive_lower), direction, point)
        next_length = np.linalg.norm(point, axis=-1)
        threshold = np.where((cutoff == 0) & (count > 1), tolerance, 1e-15)
        done |= (count == 4) | (next_length < threshold)
        if step:
            done |= abs(next_length - length) < 1e-15
    witness = np.sum(vertices * weights[..., None], axis=1)
    side = np.where(np.all((weights == 0) | (vertices[..., 6] == vertices[:, :1, 6]), axis=1), vertices[:, 0, 6], 0)
    length = np.linalg.norm(direction, axis=-1)
    if cutoff == 0:
        support = _support(poses, sizes, -_scale(direction, _divide(1, length)), radius, margin)
        separated |= (count < 4) & (length >= 1e-15) & (_dot(direction, _diff(support)) > 0)
    return witness, side, separated, vertices, count, length


def _clip(poses, sizes, margin, witness, side, eligible):
    cap, mat, cyl, cylmat = poses
    axis = mat[:, :, 2]
    normal = _scale(cylmat[:, :, 2], side)
    center = witness - _scale(axis, _dot(witness - cap, axis))
    half = axis * sizes[0][1]
    edge = np.stack((center - half, center + half), axis=1)
    face = _native_cylinder_pair._cap(cyl, cylmat, np.broadcast_to(sizes[1], (len(cyl), len(sizes[1]))), side)
    polygon, count = _native_cylinder_pair._clip(face, normal, edge, 2 * eligible, np.full_like(side, .5 * margin))
    first, second = np.triu_indices(polygon.shape[1], 1)
    delta = polygon[:, second] - polygon[:, first]
    best = np.argmax(np.where(second < count[:, None], _dot(delta, delta), -1), axis=1)
    points = polygon[np.arange(len(cap))[:, None], np.stack((first[best], second[best]), axis=1)]
    depths = _dot(points - face[:, :1], normal[:, None])
    valid = np.arange(2) < count[:, None]
    pos = points - (depths - .5 * margin)[..., None] * normal[:, None] * .5
    return valid, depths + .5 * margin, pos, np.broadcast_to(-normal[:, None], pos.shape)


def _epa(poses, sizes, margin, tolerance, iterations, simplex, count):
    """Expand the enclosing hull; singleton edges of visible faces form the horizon."""
    cap = poses[0]
    rows = np.arange(len(cap))
    iterations = min(iterations, 1000)
    vertices = np.zeros((len(cap), 5 + iterations, 7), dtype=cap.dtype)
    vertices[:, :4] = simplex
    first, second, third = _diff(simplex[:, :3]).transpose(1, 0, 2)
    axis = _math.normalize(second - first)
    equator = np.cross(np.eye(3, dtype=cap.dtype)[abs(axis).argmin(axis=1)], axis)
    pole = np.cross(second - first, third - first)
    for index in range(2, 5):
        direction = _choose(count == 2, equator, pole if index == 4 else -pole)
        support = _support(poses, sizes, _math.normalize(direction), sizes[0][0], margin)
        vertices[:, index] = _choose((count <= index) & (count != 4), support, vertices[:, index])
        equator = -.5 * equator + .86602540378 * np.cross(axis, equator) + _scale(axis, 1.5 * _dot(axis, equator))
    faces = np.array(((0, 1, 2), (0, 3, 1), (0, 2, 3), (3, 2, 1), (0, 1, 4),
                      (0, 2, 4), (0, 3, 4), (1, 2, 4), (1, 3, 4), (2, 3, 4)))
    faces = np.broadcast_to(faces, (len(cap), *faces.shape))
    pts = _diff(vertices[rows[:, None, None], faces])
    normals = np.cross(pts[:, :, 1] - pts[:, :, 0], pts[:, :, 2] - pts[:, :, 0])
    offsets = _dot(normals[..., None, :], _diff(vertices[:, None, :5]) - pts[:, :, :1])
    present = (np.arange(5) < np.where(count == 4, 4, 5)[:, None])[:, None]
    other = ~np.any(faces[..., None] == np.arange(5), axis=2) & present
    valid = (~np.any((offsets > 0) & other, axis=2) | ~np.any((offsets < 0) & other, axis=2)) & (
        faces.max(axis=2) < present.sum(axis=2))
    done = count < 2
    witness = np.zeros_like(simplex[:, 0])
    side = np.zeros_like(cap[:, 0])
    penetration = np.zeros_like(side)
    upper = np.full_like(side, np.inf)
    floor = np.zeros_like(side)
    for iteration in range(iterations):
        pts = _diff(vertices[rows[:, None, None], faces])
        plane = np.cross(pts[:, :, 0] - pts[:, :, 1], pts[:, :, 1] - pts[:, :, 2])
        projection = _scale(plane, _divide(_dot(plane, pts[:, :, 1]), _dot(plane, plane)))
        square = _dot(projection, projection)
        lower = np.where(valid & (square >= floor[:, None]) & (square > 0), square, np.inf)
        best = lower.argmin(axis=1)
        depth = np.sqrt(lower[rows, best])
        done |= ~np.isfinite(depth) | (depth > upper)
        if done.all():
            break
        chosen = vertices[rows[:, None], faces[rows, best]]
        _, weights, _ = _triangle(*_diff(chosen).transpose(1, 0, 2))
        witness = _choose(~done, np.sum(chosen * np.stack(weights, axis=1)[..., None], axis=1), witness)
        side = np.where(done, side, np.where((chosen[:, :, 6] == chosen[:, :1, 6]).all(axis=1), chosen[:, 0, 6], 0))
        projected = projection[rows, best]
        direction = _divide(projected, depth[:, None])
        support = _support(poses, sizes, direction, sizes[0][0], margin)
        bound = _divide(_dot(projected, _diff(support)), depth)
        if iteration == 0:
            done |= bound < depth - tolerance
        penetration = np.where(done, penetration, depth)
        done |= bound - depth < tolerance
        if done.all():
            break
        upper = np.minimum(upper, bound)
        floor = lower[rows, best]
        visible = valid & (_dot(projection, _diff(support)[:, None]) - square > 1e-15)
        visible[rows, best] = True
        edges = np.stack((faces, np.roll(faces, -1, axis=2)), axis=-1).reshape(len(cap), -1, 2)
        key = np.where(visible.repeat(3, axis=1), edges.min(axis=2) * vertices.shape[1] + edges.max(axis=2), -1)
        order = np.argsort(key, axis=1)
        key = key[rows[:, None], order]
        horizon = (key >= 0) & (key != np.roll(key, 1, axis=1)) & (key != np.roll(key, -1, axis=1))
        edges = edges[rows[:, None], order]
        insert = 5 + iteration
        vertices[:, insert] = support
        faces = np.concatenate((faces, np.concatenate((np.full_like(edges[:, :, :1], insert), edges), axis=2)), axis=1)
        valid = np.concatenate((valid & ~visible, horizon), axis=1)
        keep = np.argsort(~valid, axis=1, stable=True)[:, :2 * insert]
        valid, faces = valid[rows[:, None], keep], faces[rows[:, None], keep]
    return witness, side, penetration


def _native(poses, sizes, margin, multiccd, tolerance, iterations):
    radius = sizes[0][0]
    witness, side, separated, _, _, length = _gjk(poses, sizes, 0, 0, tolerance, iterations, radius + margin)
    normal = _math.normalize(-_diff(witness))
    deep = ~separated & (length <= tolerance)
    cap = witness[:, :3] + normal * (radius + .5 * margin)
    cyl = witness[:, 3:6] - normal * (.5 * margin)
    dist = length - radius
    if deep.any():
        _, _, outside, simplex, count, full_length = _gjk(poses, sizes, radius, margin, tolerance, iterations, 0)
        enclosed = deep & ~outside & (full_length <= tolerance)
        recovered, feature, depth = _epa(poses, sizes, margin, tolerance, iterations, simplex,
                                         np.where(enclosed, count, 0))
        side = np.where(deep, feature, side)
        cap = _choose(deep, recovered[:, :3], cap)
        cyl = _choose(deep, recovered[:, 3:6], cyl)
        dist = np.where(deep, margin - depth, dist)
    valid = ~separated & (dist < margin)
    pos = (cap + cyl) * .5
    normal = _math.normalize(cap - cyl)
    if not multiccd:
        return valid[:, None], dist[:, None], pos[:, None], normal[:, None]
    axis, pole = poses[1][:, :, 2], poses[3][:, :, 2]
    eligible = valid & (abs(_dot(axis, pole)) < .0888) & (_dot(cyl - cap, pole) * side > 1e-15)
    mask, distances, points, normals = _clip(poses, sizes, margin, cap, side, eligible)
    fallback = ~mask.any(axis=1)
    mask[:, 0] |= fallback & valid
    distances[:, 0] = np.where(fallback, dist, distances[:, 0])
    points[:, 0] = _choose(fallback, pos, points[:, 0])
    return mask, distances, points, _choose(fallback[:, None], normal[:, None], normals)


def _mpr(poses, sizes, margin, tolerance, iterations):
    """Discover a portal on the center-to-origin ray, then refine its outer face."""
    cap, _, cyl, _ = poses
    center = cap - cyl
    eps = 2.220446049250313e-16
    center = _choose((abs(center) < eps).all(axis=1), np.array([10 * eps, 0, 0], dtype=cap.dtype), center)

    def unit(direction):
        return _scale(direction, _divide(1, np.sqrt(_dot(direction, direction))))

    def support(direction):
        return _support(poses, sizes, direction, sizes[0][0], margin, True)

    direction = unit(-center)
    first = support(direction)
    axis = np.cross(center, _diff(first))
    hit = _dot(direction, _diff(first)) > eps
    segment = _dot(axis, axis) < eps
    distance = margin - np.linalg.norm(_diff(first), axis=-1)
    pos = (first[:, :3] + first[:, 3:6]) * .5
    axis = unit(axis)
    second = support(axis)
    searching = hit & ~segment
    hit &= segment | (_dot(axis, _diff(second)) > eps)
    axis = unit(np.cross(_diff(first) - center, _diff(second) - center))
    flip = _dot(axis, center) > 0
    first, second = _choose(flip, second, first), _choose(flip, first, second)
    axis = _choose(flip, -axis, axis)
    third = np.zeros_like(first)
    searching &= hit
    while searching.any():
        third = _choose(searching, support(axis), third)
        hit &= ~searching | (_dot(_diff(third), axis) > eps)
        replace2 = searching & (_dot(np.cross(_diff(first), _diff(third)), center) < -eps)
        replace1 = searching & ~replace2 & (_dot(np.cross(_diff(third), _diff(second)), center) < -eps)
        first, second = _choose(replace1, third, first), _choose(replace2, third, second)
        axis = unit(np.cross(_diff(first) - center, _diff(second) - center))
        searching = hit & (replace1 | replace2)

    active = hit & ~segment
    enclosed = np.zeros_like(hit)
    steps = np.zeros_like(hit, dtype=int)
    while active.any():
        one, two, three = _diff(first), _diff(second), _diff(third)
        axis = unit(np.cross(two - one, three - one))
        enclosed |= _dot(axis, one) >= -eps
        fourth = support(axis)
        tip = _diff(fourth)
        height = _dot(tip, axis)
        gap = height - np.maximum.reduce([_dot(point, axis) for point in (one, two, three)])
        stop = (gap < tolerance) | (abs(gap - tolerance) < eps * np.maximum(1, np.maximum(abs(gap), tolerance)))
        hit &= ~active | enclosed | (~stop & (height >= -eps))
        active &= hit & ~(enclosed & (stop | (steps > iterations)))
        steps += enclosed
        plane = np.cross(tip, center)
        positive = _dot(one, plane) > 0
        update1 = active & ((positive & (_dot(two, plane) > 0)) | (~positive & (_dot(three, plane) <= 0)))
        update2 = active & ~positive & ~update1
        first = _choose(update1, fourth, first)
        second = _choose(update2, fourth, second)
        third = _choose(active & ~update1 & ~update2, fourth, third)
    hit &= segment | enclosed
    one, two, three = _diff(first), _diff(second), _diff(third)
    axis = unit(np.cross(two - one, three - one))
    weights = np.stack((_dot(np.cross(one, two), three), _dot(np.cross(three, two), center),
                        _dot(np.cross(center, one), three), _dot(np.cross(two, one), center)), axis=-1)
    projected = np.stack((np.zeros_like(distance), _dot(np.cross(two, three), axis),
                          _dot(np.cross(three, one), axis), _dot(np.cross(one, two), axis)), axis=-1)
    weights = _choose(weights.sum(axis=1) <= eps, projected, weights)
    reciprocal = _divide(1, weights.sum(axis=1))
    points = np.stack((np.concatenate((cap, cyl), axis=1), first[:, :6], second[:, :6], third[:, :6]), axis=1)
    witness = _scale(np.sum(points * weights[..., None], axis=1), reciprocal)
    pos = _choose(segment, pos, .5 * (witness[:, :3] + witness[:, 3:]))
    simplex = np.stack((first, second, third, third), axis=1)
    closest, _ = _closest(simplex, np.full(len(cap), 3))
    depth = np.linalg.norm(closest, axis=1)
    return hit, np.where(segment, distance, margin - depth), pos


def _legacy_unit(vec):
    length = np.sqrt(_dot(vec, vec))
    return _choose(length < 1e-15, np.array([1, 0, 0], dtype=vec.dtype), _scale(vec, _divide(1, length)))


def _perturbation_frame(normal):
    """Preserve mju_makeFrame's double-cross order for the next MPR query."""
    primary = _legacy_unit(normal)
    seed = np.eye(3, dtype=normal.dtype)[np.where(abs(primary[..., 1]) < .5, 1, 2)]
    tangent = _legacy_unit(np.cross(np.cross(primary, seed), primary))
    return np.stack((primary, tangent, np.cross(primary, tangent)), axis=-2)


def _legacy(poses, sizes, margin, multiccd, tolerance, iterations):
    cap, capmat, cyl, cylmat = poses

    def fixed_normal(point):
        first = _mv(capmat.swapaxes(1, 2), point - cap)
        first[:, 2] -= np.clip(first[:, 2], -sizes[0][1], sizes[0][1])
        second = _mv(cylmat.swapaxes(1, 2), point - cyl)
        height = abs(second[:, 2])
        use = (height <= .95 * sizes[1][1]) & (abs(sizes[1][1] - height) >= .25 * abs(
            sizes[1][0] - np.linalg.norm(second[:, :2], axis=1)))
        second[:, 2] = 0
        normal = _mv(capmat, _legacy_unit(first))
        return _choose(use, _legacy_unit(normal - _mv(cylmat, _legacy_unit(second))), normal)

    hit, dist, pos = _mpr(poses, sizes, margin, tolerance, iterations)
    normal = fixed_normal(pos)
    masks, points, normals = [hit], [pos], [normal]
    if multiccd:
        separation = .001 * min(sizes[0][0] + sizes[0][1], np.linalg.norm(sizes[1][:2]))
        frame = _perturbation_frame(normal)
        for axis in (frame[:, 1], frame[:, 2]):
            for angle in (-.001, .001):
                quat = _math.axis_angle_to_quat(axis, angle)
                rot = _math.quat_to_mat(quat)
                scalar, xx, yy, zz = (quat * quat).T
                rot[:, 0, 0] = (scalar - yy) + (xx - zz)
                rot[:, 1, 1] = (scalar + yy) - (xx + zz)
                rot[:, 2, 2] = (scalar - yy) - (xx - zz)
                inv = rot.swapaxes(1, 2)
                moved = (cap - (_mv(rot, pos - cap) - (pos - cap)),
                         np.sum(rot[..., None] * capmat[:, None], axis=2),
                         cyl - (_mv(inv, pos - cyl) - (pos - cyl)),
                         np.sum(inv[..., None] * cylmat[:, None], axis=2))
                valid, _, point = _mpr(moved, sizes, margin, tolerance, iterations)
                valid &= hit
                for mask, previous in zip(masks, points, strict=True):
                    valid &= ~mask | (np.linalg.norm(previous - point, axis=1) > separation)
                masks.append(valid)
                points.append(point)
                normals.append(fixed_normal(point))
    valid = np.stack(masks, axis=1)
    return valid, np.broadcast_to(dist[:, None], valid.shape), np.stack(points, axis=1), np.stack(normals, axis=1)


def capsule_cylinder_contacts(cap_pos, cap_mat, cap_size, cyl_pos, cyl_mat, cyl_size, *, margin=0,
                              disableflags=0, ccd_tolerance=1e-6, ccd_iterations=35):
    """Return (valid, dist, pos, frame) with an environment and a pair-local slot axis.

    Poses are world-frame (N,3) and (N,3,3); sizes start with radius and half-length.
    Pass the effective pair detection margin and the model's CCD options. Frame rows
    start with the capsule-to-cylinder normal. Only masked-in records are meaningful.
    """
    poses = cap_pos, cap_mat, cyl_pos, cyl_mat
    sizes = tuple(np.asarray(size, dtype=cap_pos.dtype) for size in (cap_size, cyl_size))
    detect = _legacy if disableflags & DisableBit.NATIVECCD else _native
    mask, dist, pos, normal = detect(poses, sizes, cap_pos.dtype.type(margin), not disableflags & DisableBit.MULTICCD,
                                     ccd_tolerance, ccd_iterations)
    frame = _math.make_frame(normal)
    return mask, np.where(mask, dist, 0), _choose(mask, pos, 0), np.where(mask[..., None, None], frame, 0)
