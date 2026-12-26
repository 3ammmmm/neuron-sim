# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched cylinder support; masked GJK, EPA and clipping.
"""Convex support identities carried through the native device simplex and horizon loops."""

from itertools import combinations

import nki.language as nl

from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase import native_capsule_cylinder_pair as ccd
from neuron_sim.contact.narrowphase.native_cylinder_pair.kernel import _Geometry
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="convex_penetration_features",
    summary="Convex support identities carried through the native device simplex and horizon loops.",
    reference=(),
    kernel=("emit", "incident"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def _support(work, pair, direction):
    points, indices = [], []
    for (columns, position, rotation, previous), ray in zip(pair, (direction, work.negate(direction)), strict=True):
        local = tuple(work.dotv(axis, ray) for axis in zip(*rotation, strict=True))
        scores = work.dotv(columns, local)
        best = work.index(scores)
        cached = work.gather(scores, previous)
        better = work.op('greater', work.gather(scores, best), cached)
        index = work.choose(better, best, previous)
        work.cx.issue('copy', previous, index)
        vertex = tuple(work.gather(column, index) for column in columns)
        points.append(tuple(work.op('add', work.dotv(row, vertex), position.cols(dim))
                            for dim, row in enumerate(rotation)))
        indices.append(index)
    return (*work.diff(*points), *points[0], *points[1], *indices)


def _roll(cx, start, iterations, live):
    flag = cx.temp(1, 1, nl.int32)
    body = ('ccd_if', flag.ref(), live.ref(), tuple(cx.ops[start:]))
    cx.ops[start:] = [('ccd_loop', None, iterations, (body,))]
    cx.instructions['Vector'] += 2
    cx.release(flag)


def _gjk(cx, pair, center, detected, tolerance, iterations):
    work = _Geometry(cx)
    op = work.op
    coords = tuple(work.temp(1, 4) for _ in range(11))
    weights = work.temp(1, 4)
    ages = work.temp(1, 4)
    for tile in (*coords, weights, ages):
        cx.issue('fill', tile, tile, 0.)
    live, separated = op('copy', detected), work.constant(0.)
    direction = tuple(op('copy', val) for val in center)
    coincident = op('lt', work.dotv(direction, direction), 1e-30)
    cx.issue('copy_if', direction[0], work.constant(1.), coincident)
    work.keep(*coords, weights, ages, live, separated, *direction)
    start = len(cx.ops)
    active = op('greater', weights, work.constant(0.))
    initial = op('le', work.sum(active), 0.)
    support = _support(work, pair, work.negate(work.unit(direction)))
    lower = work.dotv(direction, support[:3])
    outside = op('greater', lower, work.constant(0.))
    cx.issue('copy_if', separated, work.constant(1.), op('mul', live, outside))
    progress = work.dotv(direction, work.diff(direction, support[:3]))
    stop = op('mul', op('le', initial, 0.), op('lt', progress, .5 * tolerance ** 2))
    cx.issue('copy_if', live, work.constant(0.), op('ge', op('add', stop, outside), 1.))
    vacant = op('le', active, 0.)
    insert = op('mul', live, work.equal(work.index(vacant), work.ramp(4)))
    cx.issue('offset', ages, ages, 1.)
    cx.issue('copy_if', ages, op('fill', ages, 0.), insert)
    for tile, value in zip(coords, support, strict=True):
        cx.issue('copy_if', tile, work.expand(value, (1, 4)), insert)
    new, point = ccd._closest(work, coords[:3], op('add', active, insert))
    cx.issue('copy_if', weights, new, work.expand(live, (1, 4)))
    for target, value in zip(direction, point, strict=True):
        cx.issue('copy_if', target, value, live)
    size = work.sum(op('greater', weights, work.constant(0.)))
    limit = work.choose(op('ge', size, 2.), work.constant(tolerance ** 2), 1e-30)
    done = op('ge', op('add', op('ge', size, 4.), op('greater', limit, work.dotv(point, point))), 1.)
    cx.issue('copy_if', live, work.constant(0.), done)
    _roll(cx, start, iterations, live)
    work.keep(*coords, weights, ages, separated, *direction)
    active = op('greater', weights, work.constant(0.))
    size = work.sum(active)
    square = work.dotv(direction, direction)
    check = _support(work, pair, work.negate(work.unit(direction)))
    outside = op('mul', op('ge', square, 1e-30), op('greater', work.dotv(direction, check[:3]), work.constant(0.)))
    done = op('add', op('ge', size, 4.), op('lt', square, tolerance ** 2))
    enclosed = op('mul', op('ge', done, 1.), op('le', op('add', separated, outside), 0.))
    count = op('mul', size, enclosed)
    priority = work.choose(active, ages, -1.)
    order = []
    for _ in range(4):
        idx = work.index(priority)
        order.append(idx)
        priority = work.choose(work.equal(idx, work.ramp(4)), op('fill', priority, -8.), priority)
    indices = work.own(_math._join(cx, *order))
    packed = tuple(work.gather(tile, indices) for tile in coords)
    work.keep(*packed, count)
    return packed, count


def _quotient(work, numerator, denominator):
    """Restoring division: emit 24 significand bits, then round once."""
    op = work.op

    def inverse_scale(value):
        usable = op('ge', value, 2.**-126)
        return work.own(emit_recip_or(work.cx, value, usable, 0.,
                                      seed=lambda cx, tile: cx.binary('recip_exact', tile), steps=0))

    magnitude = op('abs', numerator)
    scale = op('mask_bits', magnitude, 0x7f800000)
    divisor_scale = inverse_scale(op('mask_bits', denominator, 0x7f800000))
    divisor = op('mul', op('abs', denominator), divisor_scale)
    scaled = op('mul', magnitude, inverse_scale(scale))
    small = op('greater', divisor, scaled)
    remainder = work.choose(small, op('scale', scaled, 2.), scaled)
    quotient = op('fill', scaled, 0.)
    start = len(work.cx.ops)
    take = op('le', op('greater', divisor, remainder), 0.)
    rest = op('sub', remainder, op('mul', take, divisor))
    work.cx.issue('scale', remainder, rest, 2.)
    work.cx.issue('add', quotient, op('scale', quotient, 2.), take)
    work.cx.ops[start:] = [('ccd_loop', None, 24, tuple(work.cx.ops[start:]))]
    rounded = op('add', quotient, op('greater', remainder, divisor))
    factor = op('mul', scale, divisor_scale)
    factor = work.choose(small, op('scale', factor, .5), factor)
    value = op('mul', op('scale', rounded, 2.**-23), factor)
    return op('mul', value, op('mul', work.sign(numerator), work.sign(denominator)))


def _project(work, first, second, third):
    """Native plane projection visits the selected face in reverse vertex order."""
    op = work.op
    normal = work.crossv(work.diff(first, second), work.diff(second, third))
    ratio = _quotient(work, work.dotv(normal, second), work.dotv(normal, normal))
    projection = tuple(op('mul', val, ratio) for val in normal)
    square = work.dotv(projection, projection)
    valid = op('ge', square, 2.**-116)
    depth = work.custom('convex_sqrt', work.temp(1, 1), work.choose(valid, square, 1.), engine='GpSimd')
    return projection, work.choose(valid, depth, 0.)


def _witness(work, chosen, projection):
    """Interpolate each world point independently using the dominant projected minor."""
    op = work.op
    first, second, third = (vertex[:3] for vertex in chosen)
    edge, side = work.diff(second, first), work.diff(third, first)
    area = work.crossv(edge, side)
    axis = work.index(work.join(tuple(op('abs', val) for val in area)))
    relative = [work.diff(vertex[:3], projection) for vertex in chosen]
    minors = [work.gather(work.join(work.crossv(relative[idx-2], relative[idx-1])), axis) for idx in range(3)]
    total = op('add', op('add', minors[0], minors[1]), minors[2])
    weights = _quotient(work, work.join(minors), work.expand(total, (1, 3)))
    components = tuple(weights.cols(idx) for idx in range(3))
    points = tuple(work.dotv(values, components) for values in zip(*(vertex[3:9] for vertex in chosen), strict=True))
    ids = tuple(vertex[side] for side in (9, 10) for vertex in chosen)
    return points, ids


def _epa(cx, pair, simplex, count, tolerance, iterations):
    """Seed the convex hull from up to five vertices and expand its exposed horizon."""
    work = _Geometry(cx)
    op = work.op
    iterations = min(iterations, 1000)
    width = 5 + iterations
    capacity = ((2 * width + 7) // 8) * 8
    zero = work.constant(0.)

    diff = work.diff

    verts = tuple(work.temp(1, width) for _ in simplex)
    for tile, src in zip(verts, simplex, strict=True):
        cx.issue('fill', tile, tile, 0.)
        cx.issue('copy', tile.cols(0, 4), src)
    first, second, third = (tuple(val.cols(idx) for val in verts[:3]) for idx in range(3))
    edge = diff(second, first)
    line = work.unit(edge)
    normal = work.crossv(edge, diff(third, first))
    magnitude = work.own(_math._join(cx, *(op('abs', val) for val in line)))
    least = work.index(op('neg', magnitude))
    basis = tuple(work.equal(least, work.constant(idx)) for idx in range(3))
    equator = work.crossv(basis, line)
    two = work.equal(count, work.constant(2.))
    for idx in range(2, 5):
        direction = work.pick(two, equator, normal if idx == 3 else work.negate(normal))
        fields = _support(work, pair, work.unit(direction))
        mask = op('mul', op('le', count, float(idx)), op('lt', count, 4.))
        for tile, val in zip(verts, fields, strict=True):
            cx.issue('copy_if', tile.cols(idx), val, mask)
        cross = work.crossv(line, equator)
        rotated = tuple(op('add', op('scale', val, -.5), op('scale', orth, .86602540378))
                        for val, orth in zip(equator, cross, strict=True))
        equator = work.along(rotated, op('scale', work.dotv(line, equator), 1.5), line)
        work.keep(*verts, zero, *normal, *line, two, *equator)

    tetra = ((0, 1, 2), (0, 3, 1), (0, 2, 3), (3, 2, 1))
    initial = tetra + tuple((*edge, 4) for edge in combinations(range(4), 2))
    faces = [work.temp(1, capacity) for _ in range(3)]
    for corner, tile in enumerate(faces):
        cx.issue('fill', tile, tile, 0.)
        cx.issue('copy', tile.cols(0, len(initial)), work.table([face[corner] for face in initial]))
    corners = [tuple(work.gather(val, idx) for val in verts[:3]) for idx in faces]
    normal = work.crossv(diff(corners[1], corners[0]), diff(corners[2], corners[0]))
    positive, negative = zero, zero
    four = work.equal(count, work.constant(4.))
    seed = (*verts, *faces, zero, four, *normal, *corners[0])
    work.keep(*seed)
    for idx in range(5):
        delta = diff(tuple(val.cols(idx) for val in verts[:3]), corners[0])
        offset = work.dotv(normal, delta)
        other = work.constant(1.)
        for face in faces:
            other = op('mul', other, op('ge', op('abs', op('offset', face, -float(idx))), .5))
        if idx == 4:
            other = op('mul', other, op('le', four, 0.))
        positive = op('add', positive, op('mul', other, op('greater', offset, zero)))
        negative = op('add', negative, op('mul', other, op('lt', offset, 0.)))
        work.keep(*seed, positive, negative)
    ids = op('copy', work.ids(capacity))
    active = op('mul', op('lt', ids, float(len(initial))), op('le', op('mul', positive, negative), 0.))
    active = op('mul', active, op('le', op('add', faces[2], four), 4.))
    floor, upper = work.constant(0.), work.constant(3.4e38)
    live = op('ge', count, 2.)
    cursor = work.constant(5.)
    witness = tuple(work.constant(0.) for _ in range(7))
    vramp = op('copy', work.ids(width))
    ranks = op('offset', ids, 1.)
    state = (*verts, *faces, active, floor, upper, live, cursor, *witness, vramp, ranks, zero, four)
    work.keep(*state)
    start = len(cx.ops)
    corners = [tuple(work.gather(val, idx) for val in verts[:3]) for idx in faces]
    edge, other = diff(corners[1], corners[0]), diff(corners[2], corners[0])
    normal = work.unit(work.crossv(edge, other))
    plane = work.dotv(normal, corners[0])
    sign = work.sign(plane)
    normal = tuple(op('mul', sign, val) for val in normal)
    planes = op('abs', plane)
    work.keep(*state, *normal, planes, plane)
    eligible = op('mul', active, op('ge', op('sub', planes, floor), 0.))
    eligible = op('mul', eligible, op('greater', planes, zero))
    best = work.index(work.choose(eligible, op('neg', planes), -3.4e38))
    depth = work.gather(planes, best)
    keep = op('mul', work.gather(eligible, best), op('le', op('sub', depth, upper), 0.))
    cx.issue('mul', live, live, keep)
    selected = [work.gather(idx, best) for idx in faces]
    triangle = [tuple(work.gather(val, index) for val in verts[:3]) for index in selected]
    projection, distance = _project(work, *triangle)
    for target, value in zip(witness, (*selected, distance, *projection), strict=True):
        cx.issue('copy_if', target, value, live)
    work.keep(*state, *normal, planes, plane, depth, *projection, distance)
    unit = _quotient(work, work.join(projection), work.expand(distance, (1, 3)))
    fields = _support(work, pair, tuple(unit.cols(idx) for idx in range(3)))
    bound = op('mul', work.dotv(projection, fields[:3]), work.inverse(distance))
    cx.issue('mul', live, live, op('ge', op('sub', bound, distance), tolerance))
    cx.issue('copy', floor, depth)
    cx.issue('copy_if', upper, bound, op('greater', upper, bound))
    visible = op('mul', active, op('greater', work.dotv(normal, fields[:3]), planes))
    mask = work.expand(work.equal(vramp, cursor), (1, width))
    for tile, val in zip(verts, fields, strict=True):
        cx.issue('copy_if', tile, work.expand(val, (1, width)), mask)
    work.keep(*state, visible, plane)

    flipped = op('mul', op('lt', plane, 0.), op('le', four, 0.))
    second = work.choose(flipped, faces[2], faces[1])
    third = work.choose(flipped, faces[1], faces[2])
    starts = work.own(_math._join(cx, faces[0], second, third))
    ends = work.own(_math._join(cx, second, third, faces[0]))
    visible3 = work.own(_math._join(cx, visible, visible, visible))
    keys = work.choose(visible3, op('add', op('scale', starts, width), ends), -1.)
    reverse = work.choose(visible3, op('add', op('scale', ends, width), starts), -2.)
    horizon = op('mul', visible3, op('ge', ccd._find(work, keys, reverse), float(3 * capacity)))
    keep = work.own(_math._join(cx, op('sub', active, visible), horizon))
    work.keep(*state, starts, ends, keep)
    ones = op('fill', keep, 1.)
    prefix = work.custom('ccd_scan', work.temp(*keep.shape), ones, keep, count=cx.G)
    packed = ccd._find(work, work.choose(keep, prefix, -1.), ranks)
    valid = op('lt', packed, float(4 * capacity))
    index = work.choose(valid, packed, 0.)
    new = (work.expand(cursor, starts.shape), starts, ends)
    for tile, incoming in zip(faces, new, strict=True):
        source = work.own(_math._join(cx, tile, incoming))
        cx.issue('copy', tile, work.gather(source, index))
    cx.issue('copy', active, valid)
    cx.issue('offset', cursor, cursor, 1.)
    _roll(cx, start, iterations, live)
    chosen = [tuple(work.gather(val, idx) for val in verts) for idx in witness[:3]]
    points, ids = _witness(work, chosen, witness[4:])
    depth = witness[3]
    work.keep(*points, *ids, depth)
    return points, ids, depth


def emit(cx, hulls, poses, center, detected, iterations):
    work = _Geometry(cx)
    pair = []
    for hull, (position, matrix) in zip(hulls, poses, strict=True):
        rotation = tuple(tuple(matrix.cols(3 * row + col) for col in range(3)) for row in range(3))
        pair.append((tuple(work.table(column) for column in hull.vert.T), position, rotation, work.constant(0.)))
    origin = tuple(center.rows(dim, 1) for dim in range(3))
    simplex, count = _gjk(cx, pair, origin, detected, 1e-15, iterations)
    points, ids, depth = _epa(cx, pair, simplex, count, 1e-7, iterations)
    _math._release(cx, *simplex, count)
    for value in (*points, *ids, depth):
        work.own(value)
    hit = work.op('mul', detected, work.op('greater', depth, work.constant(0.)))
    axis = work.join(work.unit(work.diff(points[:3], points[3:])))
    midpoint = work.join(tuple(work.op('scale', work.op('add', left, right), .5)
                               for left, right in zip(points[:3], points[3:], strict=True)))
    point = work.op('sub', midpoint, poses[1][0])
    result = hit, point, axis, work.op('neg', depth), *ids
    work.keep(*result)
    return result


def incident(work, features, ids, projected, opposite):
    op = work.op
    first, second, third = ids
    distinct = op('le', work.equal(first, second), 0.)
    extra = op('le', op('add', work.equal(first, third), work.equal(second, third)), 0.)
    dimension = op('add', distinct, extra)

    def contains(table):
        columns = [work.table(column) for column in table.T]
        mask = None
        for index in ids:
            match = work.equal(columns[0], index)
            for column in columns[1:]:
                match = op('add', match, work.equal(column, index))
            present = op('ge', match, 1.)
            mask = present if mask is None else op('mul', mask, present)
        return mask, columns

    faces, _ = contains(features.face)
    for group in features.subface:
        if group.sum() < 2:
            continue
        native = features.face[group]
        shared, _ = contains(native.reshape(1, -1))
        vertex = op('mul', work.equal(opposite[0], opposite[1]), work.equal(opposite[0], opposite[2]))
        spanning = op('mul', shared, op('mul', vertex, op('ge', dimension, 2.)))
        members = work.table(group)
        inside = op('mul', members, projected)
        refine = op('mul', spanning, op('ge', work.sum(inside), 1.))
        faces = work.choose(refine, inside, faces)
    edges, ends = contains(features.edge)
    if features.directed:
        allowed = op('ge', op('add', dimension, work.equal(ends[0], first)), 1.)
        edges = op('mul', edges, allowed)
    return faces, edges, dimension, work.equal(ends[1], first)
