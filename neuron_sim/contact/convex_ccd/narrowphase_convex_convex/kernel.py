# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched hull pairs; batched support features and clipping; batched support; resident SAT, clipping and witnesses.
"""Four resident candidates per box/mesh or mesh/mesh pair."""

from itertools import batched, combinations, product

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.contact.convex_ccd import convex_face_pair as _convex_face_pair
from neuron_sim.contact.convex_ccd.convex_sat import kernel as _convex_sat
from neuron_sim.contact.narrowphase import cylinder_cap_four as _cylinder_cap_four
from neuron_sim.contact.convex_ccd import convex_penetration_features as penetration
from neuron_sim.contact.convex_ccd import convex_separated_witness as witness
from neuron_sim.contact.convex_ccd import convex_single_pair as single
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _frame
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex.static import BINDING, tables


def _transpose(work, tile):
    rows, cols = tile.shape
    result = work.temp(cols, rows)
    for row in range(rows):
        for col in range(cols):
            work.cx.issue('copy', result.rows(col, 1).cols(row), tile.rows(row, 1).cols(col))
    return result


def _closest(cx, vertices, hulls, margin):
    """Search hull boundary simplices in the second body's translated world frame."""
    work = _convex._Work(cx)
    points = [_transpose(work, verts) for verts in vertices]
    best = None
    for side, hull in enumerate(hulls):
        other = 1 - side
        triangles = [(face[0], first, second) for face in hull.face
                     for first, second in zip(face[1:-1], face[2:], strict=True) if first != second]
        corners = [(idx,) for idx in range(len(hulls[other].vert))]
        features = [('line', hull.edge, corners), ('face', triangles, corners)]
        if not side:
            features.append(('edges', hull.edge, hulls[other].edge))
        for kind, left, right in features:
            for block in batched(product(left, right), min(128, max(1, 384 // cx.G))):
                trial = work.own(witness._features(cx, points[side], points[other], block, kind, bool(side)))
                best = trial if best is None else work.own(witness._better(cx, best, trial))
                work.keep(*points, best)
    first, second = best.cols(1, 3), best.cols(4, 3)
    delta = work.op('sub', second, first)
    normal, length = map(work.own, emit_normalize3(cx, delta))
    mid = work.op('scale', work.op('add', first, second), .5)
    absolute = work.op('abs', delta)
    major = absolute.cols(0)
    residuals = []
    for col in (1, 2):
        component = absolute.cols(col)
        larger = work.op('greater', component, major)
        residuals.append(work.choose(larger, major, component))
        major = work.choose(larger, component, major)
    remaining = work.op('mul', work.op('offset', work.op('neg', major), margin), work.op('offset', major, margin))
    detected = work.op('greater', remaining, work.op('add', *(work.op('mul', value) for value in residuals)))
    work.keep(mid, normal, length, detected)
    return mid, normal, length, detected


def _axis(work, left, right, center):
    geometry = tuple(tile for fields in zip(left, right, strict=True) for tile in fields)
    face, overlap, pair, edge_dist, edge_axis, separated = map(work.own, _convex_sat.emit_sat_gaussmap(
        work.cx, center, None, None, *geometry))
    gaps = []
    for source, other in ((left, right), (right, left)):
        low, _ = map(work.own, _convex_sat._range(work.cx, source[1], other[0]))
        _, support = map(work.own, _convex_sat._range(work.cx, source[1], source[0]))
        gap = work.op('sub', low, support)
        index = work.index(gap)
        ramp = work.ramp(gap.shape[1])
        gaps.append((work.point(gap, index, ramp), work.point(source[1], index, ramp)))
    (dist_a, axis_a), (dist_b, axis_b) = gaps
    from_b = work.op('greater', dist_b, dist_a)
    gap = work.choose(from_b, dist_b, dist_a)
    face = work.choose(separated, work.choose(from_b, work.op('neg', axis_b), axis_a), face)
    face_dist = work.choose(separated, gap, work.op('neg', overlap))
    edge = work.op('greater', edge_dist, face_dist)
    depth = work.choose(edge, edge_dist, face_dist)
    axis = work.choose(edge, edge_axis, face)
    diff = work.op('sub', left[1], face)
    owner = work.op('ge', work.sum(work.op('le', work.dot(diff, diff), 0.)), 1.)

    def extreme(vertices, direction):
        return work.point(vertices, work.index(work.dot(vertices, direction)), work.ramp(vertices.shape[1]))

    vertex = work.choose(owner, extreme(right[0], work.op('neg', face)), extreme(left[0], face))
    shift = work.op('mul', face, work.op('scale', face_dist, .5))
    point = work.op('add', vertex, work.choose(owner, work.op('neg', shift), shift))
    point = work.choose(edge, single._edge_midpoint(work, left[2], right[2], pair), point)
    return _transpose(work, point), _transpose(work, axis), depth


def _columns(work, table, indices):
    result = work.temp(table.shape[0], len(indices))
    for col, index in enumerate(indices):
        work.cx.issue('copy', result.cols(col), table.cols(int(index)))
    return result


def _incident(cx, features, matrix, vertices, axis, point, scale, simplex, side):
    work = penetration._Geometry(cx)
    tolerance = scale * (16 * 2.**-23)
    local = work.temp(3, len(features.normal))
    for col, vector in enumerate(features.normal):
        for row, value in enumerate(vector):
            cell = local.rows(row, 1).cols(col)
            work.cx.issue('fill', cell, cell, float(value))
    normals = work.own(_convex_face_pair._rotate(cx, local, matrix))
    anchor = _columns(work, vertices, features.face[:, 0])
    height = work.dot(normals, work.op('sub', point, anchor))
    adjacent = work.op('le', work.op('abs', height), tolerance)
    if (features.subface.sum(axis=1) > 1).any():
        for col in range(features.face.shape[1]):
            first = _columns(work, vertices, features.face[:, col])
            second = _columns(work, vertices, features.face[:, (col + 1) % features.face.shape[1]])
            plane = work.cross(work.op('sub', second, first), normals)
            distance = work.dot(plane, work.op('sub', point, first))
            adjacent = work.op('mul', adjacent, work.op('ge', distance, -tolerance * scale))
            work.keep(normals, adjacent)
    start, end = (_columns(work, vertices, indices) for indices in features.edge.T)
    along = work.op('sub', end, start)
    relative = work.op('sub', point, start)
    cross = work.cross(relative, along)
    square = work.dot(along, along)
    near = work.op('greater', work.op('scale', square, tolerance**2), work.dot(cross, cross))
    projection = work.dot(relative, along)
    limit = work.op('scale', square, 16 * 2.**-23)
    near = work.op('mul', near, work.op('greater', projection, work.op('neg', limit)))
    near = work.op('mul', near, work.op('greater', work.op('add', square, limit), projection))
    if features.directed:
        diff = work.op('sub', point, end)
        near = work.op('mul', near, work.op('ge', work.dot(diff, diff), tolerance**2))
    unit, _ = _convex_sat._unit(work, along)
    cosine = work.dot(normals, axis)
    dimension = work.constant(0.)
    if simplex:
        hit = simplex[0]
        indices = simplex[4:7], simplex[7:10]
        faces, edges, rank, reverse = penetration.incident(work, features, indices[side], adjacent, indices[1-side])
        adjacent = work.choose(hit, faces, adjacent)
        near = work.choose(hit, edges, near)
        dimension = work.op('mul', hit, rank)
        flip = work.op('mul', hit, reverse)
        start, end = work.choose(flip, end, start), work.choose(flip, start, end)
    facing = work.op('mul', adjacent, work.op('lt', work.op('neg', cosine), -.0888))
    if simplex:
        cosine = work.choose(hit, work.op('mul', cosine, work.op('neg', simplex[3])), cosine)
    eligible = work.op('mul', adjacent, work.op('lt', work.op('neg', cosine), -1e-15))
    result = normals, facing, eligible, start, end, near, unit, dimension
    work.keep(*result)
    return result


def _aligned(cx, reference, other, face):
    work = _convex._Work(cx)
    normals, facing, eligible = reference[:3]
    target, mask = (other[0], other[1]) if face else (other[6], other[5])
    scores = work.temp(1, normals.shape[1])
    indices = work.temp(1, normals.shape[1])
    columns = work.ramp(target.shape[1])
    for row in range(normals.shape[1]):
        cosine = work.dot(normals.cols(row), target)
        if face:
            values = work.choose(mask, work.op('neg', cosine), -1.)
            enabled = facing.cols(row)
        else:
            values = work.op('mul', mask, work.op('lt', work.op('abs', cosine), .0888))
            enabled = eligible.cols(row)
        index = work.index(values)
        score = work.point(values, index, columns)
        cx.issue('copy', scores.cols(row), work.choose(enabled, score, -1.))
        cx.issue('copy', indices.cols(row), index)
        work.keep(scores, indices, columns)
    row = work.index(scores)
    ramp = work.ramp(scores.shape[1])
    match = work.op('lt', work.op('neg', work.point(scores, row, ramp)), -.996 if face else -.5)
    col = work.point(indices, row, ramp)
    work.keep(match, row, col)
    return match, row, col


def _polygon(work, features, vertices, normals, index, width):
    normal = work.point(normals, index, work.ramp(len(features.normal)))
    polygon = work.temp(3, width)
    count = work.temp(1, 1)
    for row, face in enumerate(features.face):
        take = work.op('lt', work.op('abs', work.op('offset', index, -float(row))), .5)
        size = work.op('fill', index, float(features.count[row]))
        for dest, source in [(count, size), *((polygon.cols(col), vertices.cols(int(face[min(col, len(face)-1)])))
                                               for col in range(width))]:
            if row:
                work.cx.issue('copy_if', dest, source, work.expand(take, dest.shape))
            else:
                work.cx.issue('copy', dest, source)
    return polygon, normal, count


def _clip_side(cx, polygon, count, start, end, normal):
    """Stable partition: the first four rejected payloads can reach inactive slots."""
    work = _convex._Work(cx)
    width = polygon.shape[1]
    ramp = work.ramp(width)
    plane = work.cross(work.op('sub', end, start), normal)
    plane = work.op('mul', plane, work.own(emit_rsqrt(cx, work.dot(plane, plane))))
    height = work.dot(plane, work.op('sub', polygon, start))
    live = work.op('greater', count, ramp)
    successor = work.temp(3, width)
    cx.issue('copy', successor.cols(0, width-1), polygon.cols(1, width-1))
    cx.issue('copy', successor.cols(width-1), polygon.cols(0))
    more = work.op('greater', count, work.op('offset', ramp, 1.))
    successor = work.choose(more, successor, polygon.cols(0))
    other = work.dot(plane, work.op('sub', successor, start))
    inside, following = (work.op('lt', work.op('neg', value), 1e-15) for value in (height, other))
    crosses = work.op('abs', work.op('sub', inside, following))
    denominator = work.choose(crosses, work.op('sub', height, other), 1.)
    fraction = work.op('mul', height, work.own(emit_recip(cx, denominator)))
    crosses = work.op('mul', crosses, work.op('mul', work.op('ge', fraction, 0.), work.op('le', fraction, 1.)))
    fraction = work.choose(crosses, fraction, 0.)
    intersection = work.op('add', polygon, work.op('mul', fraction, work.op('sub', successor, polygon)))
    crosses, following = (work.op('mul', live, mask) for mask in (crosses, following))
    result = work.temp(3, width + 1)
    cx.issue('fill', result, result, 0.)
    destinations = work.ramp(width + 1)
    used = work.op('fill', count, 0.)
    rejected = work.sum(work.op('add', crosses, following))
    for col in range(width):
        for field, mask in ((intersection, crosses), (successor, following)):
            enabled = mask.cols(col)
            if col < 2:
                index = work.choose(enabled, used, rejected)
                write = work.equal(index, destinations)
                cx.issue('add', rejected, rejected, work.op('le', enabled, 0.))
            else:
                write = work.op('mul', enabled, work.equal(used, destinations))
            cx.issue('copy_if', result, work.expand(field.cols(col), result.shape), work.expand(write, result.shape))
            cx.issue('add', used, used, enabled)
            work.keep(intersection, crosses, successor, following, result, destinations, used, rejected)
    work.keep(result, used)
    return result, used


def _gather(work, field, indices):
    result = work.temp(field.shape[0], indices.shape[1])
    for row in range(field.shape[0]):
        work.cx.ops.append(('cap_gather', result.rows(row, 1).ref(), field.rows(row, 1).ref(), indices.ref()))
        work.cx.instructions['GpSimd'] += work.cx.G
    return result


def _reduce(cx, polygon, mask, dist, pos, frames, edge):
    """A clipped segment can traverse the same endpoint twice; keep C's multiplicity."""
    work = _convex._Work(cx)
    count = work.sum(mask)
    accepted = work.op('fill', count, 0.)
    rejected = work.op('copy', count)
    dest = work.ramp(polygon.shape[1])
    order = work.op('fill', dest, 0.)
    for col in range(polygon.shape[1]):
        live = mask.cols(col)
        index = work.choose(live, accepted, rejected)
        cx.issue('copy_if', order, work.expand(dest.cols(col), order.shape), work.equal(index, dest))
        cx.issue('add', accepted, accepted, work.op('copy', live))
        cx.issue('add', rejected, rejected, work.op('le', live, 0.))
        work.keep(count, accepted, rejected, dest, order)
    packed = work.temp(*order.shape, nl.uint32)
    cx.issue('copy', packed, order)
    contour = _gather(work, polygon, packed)
    index, valid = _cylinder_cap_four.emit(cx, contour, count, dedup=False)
    work.own(index)
    selected = work.temp(1, 4, nl.uint32)
    cx.issue('copy', selected, work.choose(valid, work.op('copy', index), dest.cols(0, 4)))
    source = work.temp(1, 4, nl.uint32)
    cx.issue('copy', source, _gather(work, order, selected))
    distances, positions, axes = (_gather(work, field, source) for field in (dist, pos, frames))
    for col in range(4):
        live = work.op('ge', count, float(col + 1))
        if col >= 2:
            live = work.op('mul', live, work.op('le', edge, 0.))
        cx.issue('copy', valid.cols(col), live)
    prune = work.op('mul', edge, work.op('ge', count, 3.))
    maximum = work.op('fill', count, -1.)
    selected = [work.temp(field.shape[0], 2) for field in (distances, positions)]
    for field, target in zip((distances, positions), selected, strict=True):
        cx.issue('copy', target, field.cols(0, 2))
    for first, second in combinations(range(4), 2):
        delta = work.op('sub', positions.cols(first), positions.cols(second))
        score = work.dot(delta, delta)
        take = work.op('mul', work.op('ge', count, float(second + 1)), work.op('greater', score, maximum))
        cx.issue('copy_if', maximum, score, take)
        for field, target in zip((distances, positions), selected, strict=True):
            for col, index in enumerate((first, second)):
                dest = target.cols(col)
                cx.issue('copy_if', dest, field.cols(index), work.expand(take, dest.shape))
        work.keep(count, prune, maximum, distances, positions, axes, *selected)
    for field, target in zip((distances, positions), selected, strict=True):
        cx.issue('copy_if', field.cols(0, 2), target, work.expand(prune, target.shape))
    work.keep(distances, positions, axes)
    return valid, distances, positions, axes


def _manifold(cx, features, matrices, vertices, axis, point, depth, margin, detected, scale, simplex, trace):
    work = _convex._Work(cx)
    direction = _transpose(work, axis)
    center = _transpose(work, point)
    shift = work.op('mul', work.op('scale', depth, .5), direction)
    left = tuple(map(work.own, _incident(cx, features[0], matrices[0], vertices[0], direction,
                                         work.op('sub', center, shift), scale, simplex, 0)))
    right = tuple(map(work.own, _incident(cx, features[1], matrices[1], vertices[1], work.op('neg', direction),
                                          work.op('add', center, shift), scale, simplex, 1)))
    face, first, second = map(work.own, _aligned(cx, left, right, True))
    edge_a, ref_b, id_a = map(work.own, _aligned(cx, right, left, False))
    edge_b, ref_a, id_b = map(work.own, _aligned(cx, left, right, False))
    edge_a = work.op('mul', edge_a, work.op('le', face, 0.))
    prefer_b = work.op('greater', left[7], right[7])
    edge_a = work.op('mul', edge_a, work.op('le', work.op('mul', prefer_b, edge_b), 0.))
    edge_b = work.op('mul', edge_b, work.op('le', work.op('add', face, edge_a), 0.))
    edge = work.op('add', edge_a, edge_b)
    enabled = work.op('mul', detected, work.op('add', face, edge))
    width = max(feature.face.shape[1] for feature in features)
    first = work.choose(edge_b, ref_a, first)
    second = work.choose(edge_a, ref_b, second)
    if trace is not None:
        for col, value in enumerate((simplex[0], *simplex[4:], face, edge_a, edge_b, first, second, id_a, id_b)):
            cx.issue('copy', trace.cols(col), value)
    poly_a, norm_a, size_a = _polygon(work, features[0], vertices[0], left[0], first, width)
    poly_b, norm_b, size_b = _polygon(work, features[1], vertices[1], right[0], second, width)
    ref = work.choose(edge_a, poly_b, poly_a)
    normal = work.choose(edge_a, norm_b, norm_a)
    sides = work.choose(edge_a, size_b, size_a)
    direction = work.choose(edge_b, norm_a, work.op('neg', norm_b))
    polygon = poly_b
    for col in range(2):
        ends = [work.point(side[3 + col], index, work.ramp(side[3 + col].shape[1]))
                for side, index in ((left, id_a), (right, id_b))]
        cx.issue('copy_if', polygon.cols(col), work.choose(edge_a, *ends), work.expand(edge, (3, 1)))
    count = work.choose(edge, work.op('fill', size_b, 2.), size_b)
    for side in range(ref.shape[1]):
        work.keep(ref, normal, sides, direction, polygon, count, enabled, edge_a, edge)
        more = work.op('ge', sides, float(side + 2))
        end = work.choose(more, ref.cols((side + 1) % ref.shape[1]), ref.cols(0))
        active = work.op('ge', sides, float(side + 1))
        start = work.choose(active, ref.cols(side), ref.cols(1))
        clipped, used = map(work.own, _clip_side(cx, polygon, count, start, end, normal))
        if side >= min(feature.count.min() for feature in features):
            head = clipped.cols(0, polygon.shape[1])
            skip = work.op('le', active, 0.)
            cx.issue('copy_if', head, polygon, work.expand(skip, head.shape))
            cx.issue('copy_if', used, count, skip)
        polygon, count = clipped, used
    height = work.dot(work.op('sub', polygon, ref.cols(0)), normal)
    dist = work.op('mul', height, work.op('abs', work.dot(normal, direction)))
    projected = work.op('sub', polygon, work.op('mul', height, normal))
    half = work.choose(edge_a, work.op('scale', dist, -.5), work.op('scale', dist, .5))
    pos = work.op('add', projected, work.op('mul', half, direction))
    width = polygon.shape[1]
    active = work.op('mul', work.op('greater', count, work.ramp(width)), work.op('lt', dist, margin))
    mask = work.temp(1, width, nl.int32)
    cx.issue('mul', mask, active, work.expand(enabled, active.shape))
    frame = work.own(_frame(cx, _transpose(work, direction)))
    frames = work.expand(_transpose(work, frame), (9, width))
    work.keep(polygon, mask, dist, pos, frames, edge)
    result = _reduce(cx, polygon, mask, dist, pos, frames, edge)
    work.keep()
    return result


def _face_axis(work, vertices, axis, ids):
    """The unit normal of EPA's final Minkowski face, oriented like the witness axis (reference._face_axis).

    vertices are both hulls' (3, n) vertex tables in the second body's translated world frame, axis the (1, 3)
    witness axis and ids the support indices of the face's three corners on the first body, then the second.
    The witness axis is the difference of two world points a contact depth apart and inherits their rounding
    (6e-5 at 2 m and 2 mm); the face's edges span the hulls. A face whose corners are collinear keeps axis.
    """
    scratch = _convex._Work(work.cx)
    op = scratch.op
    ramps = [scratch.ramp(table.shape[1]) for table in vertices]
    corners = []
    for corner in range(3):
        picks = []
        for side in range(2):
            pick = _convex._Work(work.cx)
            picks.append(scratch.own(pick.point(vertices[side], ids[3 * side + corner], ramps[side])))
            pick.keep(picks[-1])
        corners.append(op('sub', *picks))
    normal = scratch.cross(op('sub', corners[1], corners[0]), op('sub', corners[2], corners[0]))
    usable = op('ge', scratch.dot(normal, normal), 2.**-100)
    unit, _ = map(scratch.own, emit_normalize3(work.cx, _transpose(scratch, normal)))
    product = op('mul', unit, axis)
    facing = op('ge', op('add', op('add', product.cols(0), product.cols(1)), product.cols(2)), 0.)
    result = scratch.choose(usable, scratch.choose(facing, unit, op('neg', unit)), axis)
    scratch.keep(result)
    return work.own(result)


def _pair(cx, first, second, slots, hulls, features, margin, scale, iterations, trace):
    work = _convex._Work(cx)
    xpos, xmat = cx.fields['geom_xpos'], cx.fields['geom_xmat']
    matrices = xmat.rows(first, 1), xmat.rows(second, 1)
    origin = xpos.rows(second, 1)
    center = _transpose(work, work.op('sub', xpos.rows(first, 1), origin))
    left = tuple(map(work.own, single._world(cx, hulls[0], matrices[0], center)))
    right = tuple(map(work.own, single._world(cx, hulls[1], matrices[1], None)))
    vertices = left[0], right[0]
    point, axis, depth = _axis(work, left, right, center)
    work.keep(*vertices, point, axis, depth, center)
    detected = work.op('lt', depth, margin)
    simplex = ()
    if margin == 0 and all(feature is not None for feature in features):
        poses = ((xpos.rows(first, 1), matrices[0]), (origin, matrices[1]))
        simplex = tuple(map(work.own, penetration.emit(cx, hulls, poses, center, detected, iterations)))
        simplex = (*simplex[:2], _face_axis(work, vertices, simplex[2], simplex[4:]), *simplex[3:])
        point, axis, depth = (work.choose(simplex[0], value, old) for value, old in
                              zip(simplex[1:4], (point, axis, depth), strict=True))
    if margin > 0:
        mid, direction, length, inside = map(work.own, _closest(cx, vertices, hulls, margin))
        refine = work.op('lt', work.op('neg', depth), 0.)
        point, axis, depth, detected = (work.choose(refine, yes, no) for yes, no in
                                        ((mid, point), (direction, axis), (length, depth), (inside, detected)))
    frame = work.own(_frame(cx, axis))
    work.keep(*vertices, point, axis, frame, depth, detected, *simplex)
    records = None
    if all(feature is not None for feature in features):
        records = tuple(_transpose(work, work.own(tile)) for tile in
                        _manifold(cx, features, matrices, vertices, axis, point, depth, margin, detected, scale,
                                  simplex, trace))
    valid = cx.temp(4, 1, nl.int32)
    for row, slot in enumerate(slots):
        keep = detected if not row else work.op('fill', detected, 0.)
        distance = depth if not row else work.op('fill', depth, max(1., margin))
        values = distance, point, frame
        if records is not None:
            take = records[0].rows(row, 1)
            keep = work.choose(take, work.op('fill', detected, 1.), keep)
            replace = records[0].rows(0, 1)
            values = (work.choose(take, records[1].rows(row, 1), distance),
                      work.choose(detected if row else replace, records[2].rows(row, 1), point),
                      work.choose(replace, records[3].rows(row, 1), frame))
        cx.issue('copy', valid.rows(row, 1), keep)
        for name, value in zip(('cand_dist', 'cand_pos', 'cand_frame'), values, strict=True):
            if name == 'cand_pos':
                value = work.op('add', value, origin)
            cx.issue('copy', cx.fields[name].rows(int(slot), 1), value)
    work.keep()
    return valid


def emit(cx, model, constants=None, *, traces=None):
    """Write only this family's candidates; caller owns the returned validity tiles."""
    validity = []
    for first, second, slots, left, right, face_a, face_b, margins in tables(model.cast(np.float32)):
        for geom_a, geom_b, indices, margin in zip(first, second, slots, margins, strict=True):
            scale = max(float(model.geom_rbound[geom_a]), float(model.geom_rbound[geom_b]))
            trace = None
            if traces is not None and margin == 0 and face_a is not None and face_b is not None:
                trace = traces[f'features_{int(indices[0])}'] = cx.temp(1, 14)
            bits = _pair(cx, int(geom_a), int(geom_b), indices, (left, right), (face_a, face_b), float(margin), scale,
                         int(model.opt.ccd_iterations), trace)
            validity.append((indices, bits))
    return tuple(validity)


def _lower(tiles, ops):
    for instruction in ops:
        if instruction[0].startswith('cap_'):
            _cylinder_cap_four.execute_ops(tiles, (instruction,))
        elif instruction[0].startswith('ccd_'):
            penetration.ccd.execute_ops(tiles, (instruction,))
        else:
            _convex.execute_ops(tiles, (instruction,))


def execute_ops(tiles, ops):
    _contact_compact.execute_ops(tiles, ops, _lower)


def _build(model, group, diagnostics=False, return_validity=False):
    cx = _conv.Context(group)
    layout = make_contact_layout(model)
    dims = {'contact_' + key: (layout.ncon_max, width) for key, width in _contact_compact._WIDTH.items()}
    dims.update(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9), cand_dist=(layout.ncand, 1),
                cand_pos=(layout.ncand, 3), cand_frame=(layout.ncand, 9), pair_hit=(layout.npair, 1),
                ncon=(1, 1), flags=(1, 1),
                overflow_count=(1, getattr(model, 'noverflow', max(1, flags.counter_count()))))
    writes = tuple(name for name in BINDING.writes if all(dims[name]))
    reads = BINDING.reads if tables(model) else writes
    for name in dict.fromkeys((*reads, *writes)):
        cx.fields[name] = cx.temp(*dims[name], nl.int32 if name in _contact_compact._INT else nl.float32)
    traces = {}
    validity = emit(cx, model, traces=traces if diagnostics else None)
    if validity:
        _contact_compact.emit_compact(cx, layout, make_contact_params(model), validity=validity)
    # The live peak, as the other contact kernels report it: Context.temp refuses a tile that would take the
    # live working set past CAPACITY, and Kernel.compilation checks the compiler's own allocation. The sum of
    # every declared slot (cx.slot_bytes, kept as sbuf_estimate) counts released tiles of other shapes that
    # the compiler overlaps: at G=2 on the 24-vertex gripper it is 335,208 B where the compiler allocates
    # 212,960 B.
    bound = cx.peak
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(reads)
    exported = validity if diagnostics or return_validity else ()
    outputs = tuple(cx.fields[name].slot for name in writes) + tuple(bits.slot for _, bits in exported)
    outputs += tuple(tile.slot for tile in traces.values())
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def kernel(first, second, third, fourth=None, fifth=None, sixth=None, seventh=None, eighth=None, ninth=None,
               tenth=None, eleventh=None, twelfth=None, thirteenth=None, fourteenth=None, fifteenth=None,
               sixteenth=None, seventeenth=None):
        args = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh, twelfth,
                thirteenth, fourteenth, fifteenth, sixteenth, seventeenth)
        tiles = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(inputs):
            nisa.dma_copy(dst=tiles[index], src=args[index])
        execute_ops(tiles, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            result.append(out)
        return tuple(result)

    names = writes + tuple(f'valid_{int(indices[0])}' for indices, _ in exported) + tuple(traces)
    input_types = tuple(np.int32 if key in _contact_compact._INT else np.float32 for key in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, bound, kernel,
                        shapes[:inputs], input_types, input_names=reads, output_names=names)


def build(m, G=1, *, diagnostics=False, return_validity=False):
    return m.cache((__name__, G, diagnostics, return_validity),
                   lambda: _build(m.cast(np.float32), G, diagnostics, return_validity))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
