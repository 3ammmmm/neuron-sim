# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched cylinder support; masked GJK, EPA and clipping.
"""In-context cylinder CCD.

Device simplex and horizon loops adapted from the native capsule-cylinder pair.
"""

from itertools import combinations
from math import cos, pi, sin

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase import native_cap_slots as _native_cap_slots
from neuron_sim.contact.narrowphase import native_capsule_cylinder_pair as ccd
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _frame
from neuron_sim.types import Binding

BINDING = Binding('_native_cylinder_pair', ('geom_xpos', 'geom_xmat'),
                  ('cand_valid', 'cand_dist', 'cand_pos', 'cand_frame'))


def execute_ops(slots, ops):
    for instruction in ops:
        if instruction[0].startswith('cap_'):
            _native_cap_slots.execute_ops(slots, (instruction,))
        else:
            ccd.execute_ops(slots, (instruction,))


class _Geometry(ccd._Geometry):
    def join(self, values):
        return self.own(_math._join(self.cx, *values))

    def diff(self, first, second):
        return tuple(self.op('sub', left, right) for left, right in zip(first, second, strict=True))

    def pick(self, mask, first, second):
        return tuple(self.choose(mask, left, right) for left, right in zip(first, second, strict=True))

    def negate(self, vector):
        return tuple(self.op('neg', val) for val in vector)


def _support(work, pair, direction, margin):
    op = work.op
    unit = work.unit(direction)
    points, signs = [], []
    for (center, axes, radius, half), ray in zip(pair, (unit, work.negate(unit)), strict=True):
        local = tuple(work.dotv(axis, ray) for axis in axes)
        length, inverse = work.length(*local[:2])
        scale = work.choose(op('ge', length, 1e-15), op('scale', inverse, radius), 0.)
        sign = work.sign(local[2])
        point = work.along(center, op('scale', sign, half), axes[2])
        for index in range(2):
            point = work.along(point, op('mul', local[index], scale), axes[index])
        if margin > 0:
            point = work.along(point, work.constant(.5 * margin), ray)
        points.append(point)
        signs.append(sign)
    return (*work.diff(*points), *points[0], *signs)


def _gjk(cx, pair, margin, tolerance, iterations):
    work = _Geometry(cx)
    op = work.op
    coords = tuple(work.temp(1, 4) for _ in range(8))
    weights = work.temp(1, 4)
    for tile in (*coords, weights):
        cx.issue('fill', tile, tile, 0.)
    live, separated = work.constant(1.), work.constant(0.)
    direction = tuple(op('copy', val) for val in work.diff(pair[0][0], pair[1][0]))
    coincident = op('lt', work.dotv(direction, direction), 1e-30)
    cx.issue('copy_if', direction[0], work.constant(1.), coincident)
    work.keep(*coords, weights, live, separated, *direction)
    start = len(cx.ops)
    active = op('greater', weights, work.constant(0.))
    initial = op('le', work.sum(active), 0.)
    support = _support(work, pair, work.negate(direction), margin)
    square = work.dotv(direction, direction)
    lower = work.dotv(direction, support[:3])
    outside = op('greater', lower, work.constant(0.))
    cx.issue('copy_if', separated, work.constant(1.), op('mul', live, outside))
    stop = op('mul', op('le', initial, 0.), op('lt', op('sub', square, lower), .5 * tolerance ** 2))
    cx.issue('copy_if', live, work.constant(0.), op('ge', op('add', stop, outside), 1.))
    vacant = op('le', active, 0.)
    insert = op('mul', live, work.equal(work.index(vacant), work.ramp(4)))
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
    body = tuple(cx.ops[start:])
    cx.ops[start:] = [('ccd_loop', None, iterations, body)]
    work.keep(*coords, weights, separated, *direction)
    active = op('greater', weights, work.constant(0.))
    size = work.sum(active)
    square = work.dotv(direction, direction)
    check = _support(work, pair, work.negate(direction), margin)
    outside = op('mul', op('ge', square, 1e-30), op('greater', work.dotv(direction, check[:3]), work.constant(0.)))
    done = op('add', op('ge', size, 4.), op('lt', square, tolerance ** 2))
    enclosed = op('mul', op('ge', done, 1.), op('le', op('add', separated, outside), 0.))
    count = op('mul', size, enclosed)
    priority = op('sub', op('scale', active, 4.), work.ramp(4))
    order = []
    for _ in range(4):
        idx = work.index(priority)
        order.append(idx)
        priority = work.choose(work.equal(idx, work.ramp(4)), op('fill', priority, -8.), priority)
    indices = work.own(_math._join(cx, *order))
    packed = tuple(work.gather(tile, indices) for tile in coords)
    work.keep(*packed, count)
    return packed, count


def _epa(cx, pair, simplex, count, margin, tolerance, iterations):
    """Seed the convex hull from up to five vertices and expand its exposed horizon."""
    work = _Geometry(cx)
    op = work.op
    iterations = min(iterations, 1000)
    width = 5 + iterations
    capacity = ((2 * width + 7) // 8) * 8
    zero = work.constant(0.)

    diff = work.diff

    def support(direction):
        return _support(work, pair, direction, margin)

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
        fields = support(direction)
        mask = op('mul', op('le', count, float(idx)), op('lt', count, 4.))
        for tile, val in zip(verts, fields, strict=True):
            cx.issue('copy_if', tile.cols(idx), val, mask)
        cross = work.crossv(line, equator)
        rotated = tuple(op('add', op('scale', val, -.5), op('scale', orth, .86602540378))
                        for val, orth in zip(equator, cross, strict=True))
        equator = work.along(rotated, op('scale', work.dotv(line, equator), 1.5), line)
        work.keep(*verts, zero, *normal, *line, two, *equator)

    initial = tuple(combinations(range(5), 3))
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
    witness = tuple(work.constant(0.) for _ in range(8))
    vramp = op('copy', work.ids(width))
    ranks = op('offset', ids, 1.)
    state = (*verts, *faces, active, floor, upper, live, cursor, *witness, vramp, ranks, zero)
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
    direction = tuple(work.gather(val, best) for val in normal)
    selected = [work.gather(idx, best) for idx in faces]
    chosen = [tuple(work.gather(val, idx) for val in verts) for idx in selected]
    edge, other = diff(chosen[1][:3], chosen[0][:3]), diff(chosen[2][:3], chosen[0][:3])
    area = work.crossv(other, edge)
    inverse = work.inverse(work.dotv(area, area))
    projection = tuple(op('mul', depth, val) for val in direction)
    delta = diff(projection, chosen[0][:3])
    second = op('mul', work.dotv(work.crossv(other, delta), area), inverse)
    third = op('mul', work.dotv(work.crossv(delta, edge), area), inverse)
    for idx in range(6):
        val = op('add', chosen[0][idx], op('mul', second, op('sub', chosen[1][idx], chosen[0][idx])))
        val = op('add', val, op('mul', third, op('sub', chosen[2][idx], chosen[0][idx])))
        cx.issue('copy_if', witness[idx], val, live)
    for index in (6, 7):
        same = op('mul', work.equal(chosen[0][index], chosen[1][index]), work.equal(chosen[0][index], chosen[2][index]))
        cx.issue('copy_if', witness[index], op('mul', chosen[0][index], same), live)
    work.keep(*state, *normal, planes, plane, depth, *direction)
    fields = support(direction)
    bound = work.dotv(direction, fields[:3])
    cx.issue('mul', live, live, op('ge', op('sub', bound, depth), tolerance))
    cx.issue('copy', floor, depth)
    cx.issue('copy_if', upper, bound, op('greater', upper, bound))
    visible = op('mul', active, op('ge', op('sub', work.dotv(normal, fields[:3]), planes), 0.))
    mask = work.expand(work.equal(vramp, cursor), (1, width))
    for tile, val in zip(verts, fields, strict=True):
        cx.issue('copy_if', tile, work.expand(val, (1, width)), mask)
    work.keep(*state, visible, plane)

    flipped = op('lt', plane, 0.)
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
    new = (starts, ends, work.expand(cursor, starts.shape))
    for tile, incoming in zip(faces, new, strict=True):
        source = work.own(_math._join(cx, tile, incoming))
        cx.issue('copy', tile, work.gather(source, index))
    cx.issue('copy', active, valid)
    cx.issue('offset', cursor, cursor, 1.)
    body = tuple(cx.ops[start:])
    cx.ops[start:] = [('ccd_loop', None, iterations, body)]
    work.keep(*witness)
    return witness


def _cap(work, cylinder, sign):
    center, axes, radius, half = cylinder
    cosine = work.table([radius * cos(idx * pi / 8) if idx % 8 != 4 else 0. for idx in range(16)])
    sine = work.table([-radius * sin(idx * pi / 8) if idx % 8 else 0. for idx in range(16)])
    ring = work.along(work.along(center, cosine, axes[0]), work.op('mul', sign, sine), axes[1])
    return work.along(ring, work.op('scale', sign, half), axes[2])


def _pack(work, keep, ranks, crossing=None):
    op = work.op
    sizes = keep if crossing is None else op('add', keep, crossing)
    prefix = work.custom('ccd_scan', work.temp(*sizes.shape), op('fill', sizes, 1.), sizes, count=work.cx.G)
    keys = work.choose(keep, prefix, -1.)
    if crossing is not None:
        keys = work.join((keys, work.choose(crossing, op('sub', prefix, keep), -1.)))
    indices = ccd._find(work, keys, ranks)
    valid = op('lt', indices, float(keys.shape[1]))
    return work.choose(valid, indices, 0.), work.sum(valid)


def _clip(cx, reference, plane, polygon, count, margin):
    """Clip a cyclic xyz prefix, packing crossing before successor at each edge."""
    work = _Geometry(cx)
    op = work.op
    following = tuple(work.join((val.cols(1, 15), val.cols(0))) for val in reference)
    normals = work.crossv(work.diff(following, reference), plane)
    lengths = work.dotv(normals, work.unit(normals))
    cursor = work.constant(0.)
    ranks = op('offset', op('copy', work.ids(32)), 1.)
    work.keep(*normals, lengths, cursor, ranks)
    start = len(cx.ops)
    base = tuple(work.gather(val, cursor) for val in reference)
    inward = tuple(work.gather(val, cursor) for val in normals)
    after = work.choose(op('greater', count, ranks), ranks, 0.)
    distance = work.dotv(work.diff(polygon, base), inward)
    other = work.gather(distance, after)
    threshold = op('scale', work.gather(lengths, cursor), -1e-15)
    inside = op('greater', distance, threshold)
    next_in = op('greater', other, threshold)
    present = op('ge', op('sub', count, ranks), 0.)
    ratio = op('mul', distance, work.inverse(op('sub', distance, other)))
    crossing = op('mul', present, op('abs', op('sub', inside, next_in)))
    crossing = op('mul', crossing, op('mul', op('ge', ratio, 0.), op('le', ratio, 1.)))
    index, size = _pack(work, op('mul', present, next_in), ranks, crossing)
    for val in polygon:
        successor = work.gather(val, after)
        cut = op('add', val, op('mul', ratio, op('sub', successor, val)))
        cx.issue('copy', val, work.gather(work.join((successor, cut)), index))
    cx.issue('copy', count, size)
    cx.issue('offset', cursor, cursor, 1.)
    cx.ops[start:] = [('ccd_loop', None, 16, tuple(cx.ops[start:]))]
    work.keep(ranks)
    depth = work.dotv(work.diff(polygon, tuple(val.cols(0) for val in reference)), plane)
    keep = op('mul', op('ge', op('sub', count, ranks), 0.), op('le', depth, margin))
    index, size = _pack(work, keep, ranks)
    points = tuple(work.gather(val, index) for val in polygon)
    work.keep(*points, size)
    return points, size


def _manifold(cx, pair, valid, normal, signs, margin):
    """Return the cap-slot inputs in pair order, projecting reversed edges onto their radial plane."""
    work = _Geometry(cx)
    op = work.op
    first, second = pair
    pole1, pole2 = first[1][2], second[1][2]
    norm1, norm2 = [tuple(op('mul', sign, val) for val in axis)
                    for axis, sign in zip((pole1, pole2), signs, strict=True)]
    align = work.dotv(norm1, norm2)
    dot1, dot2 = work.dotv(norm1, normal), work.dotv(norm2, normal)
    facing = op('mul', op('greater', dot1, work.constant(.0888)), op('lt', dot2, -.0888))
    face = op('mul', op('lt', align, -.996), facing)
    parallel = op('lt', op('abs', work.dotv(pole1, pole2)), .0888)
    edge1 = op('mul', parallel, op('lt', dot2, -1e-15))
    edge2 = op('mul', parallel, op('greater', dot1, work.constant(1e-15)))
    selected = op('mul', valid, op('ge', op('add', face, op('add', edge1, edge2)), 1.))
    plane = work.pick(edge1, norm2, norm1)
    incident = _cap(work, second, signs[1])
    reference = work.pick(edge1, incident, _cap(work, first, signs[0]))
    axis = work.pick(edge1, pole1, pole2)
    radial = work.unit(work.along(plane, op('neg', work.dotv(plane, axis)), axis))
    center = work.pick(edge1, first[0], second[0])
    radius, half = (work.choose(edge1, work.constant(first[idx]), second[idx]) for idx in (2, 3))
    middle = work.along(center, op('neg', radius), radial)
    segment = tuple(work.join(values) for values in zip(work.along(middle, op('neg', half), axis),
                                                        work.along(middle, half, axis), strict=True))
    polygon = tuple(work.temp(1, 32) for _ in range(3))
    for target, ring, line in zip(polygon, incident, segment, strict=True):
        cx.issue('fill', target, target, 0.)
        cx.issue('copy', target.cols(0, 16), ring)
        cx.issue('copy', target.cols(0, 2), work.choose(face, ring.cols(0, 2), line))
    count = op('mul', selected, work.choose(face, work.constant(16.), 2.))
    work.keep(*reference, *polygon, count, *plane, *norm2, face, edge1, *axis, *middle, *radial)
    points, size = _clip(cx, reference, plane, polygon, count, margin)
    for tile in (*points, size):
        work.own(tile)
    prune = op('mul', op('le', face, 0.), op('ge', size, 3.))
    projection = work.dotv(points, axis)
    live = op('greater', size, op('copy', work.ids(32)))
    ends = [work.index(work.choose(live, score, -3.4e38)) for score in (projection, op('neg', projection))]
    indices = work.join(ends)
    for val in points:
        cx.issue('copy_if', val.cols(0, 2), work.gather(val, indices), work.expand(prune, (1, 2)))
    length = work.temp(1, 1, nl.int32)
    cx.issue('copy', length, work.choose(prune, work.constant(2.), size))
    origin = tuple(val.cols(0) for val in reference)
    direction = work.pick(face, norm2, work.negate(plane))
    depth = work.dotv(work.diff(points, origin), plane)
    factor = op('mul', depth, work.inverse(work.dotv(radial, plane)))
    reverse = work.along(points, op('neg', factor), radial)
    contour = work.temp(3, 32)
    for idx, val in enumerate(work.pick(edge1, reverse, points)):
        cx.issue('copy', contour.rows(idx, 1), val)
    outputs = (contour, length, work.join(work.pick(edge1, middle, origin)),
               work.join(work.pick(edge1, radial, plane)), work.join(work.pick(edge1, plane, direction)))
    work.keep(*outputs)
    return outputs


def emit(cx, geom_xpos, geom_xmat, geom_size, *, margin=0., multiccd=True, ccd_tolerance=1e-6, ccd_iterations=35):
    """Borrow two poses and return the six owned inputs to cap_slots.emit, excluding margin."""
    work = _Geometry(cx)
    op = work.op
    pair = []
    for index in range(2):
        center = tuple(geom_xpos.rows(index, 1).cols(col) for col in range(3))
        matrix = geom_xmat.rows(index, 1)
        axes = tuple(tuple(matrix.cols(3 * row + col) for row in range(3)) for col in range(3))
        pair.append((center, axes, *map(float, geom_size[index][:2])))
    options = float(margin), float(ccd_tolerance), int(ccd_iterations)
    simplex, count = _gjk(cx, pair, *options)
    witness = tuple(map(work.own, _epa(cx, pair, simplex, count, *options)))
    _math._release(cx, *simplex, count)
    delta = work.join(witness[:3])
    unit, depth = map(work.own, _math.emit_normalize3(cx, delta))
    valid = work.temp(1, 1, nl.int32)
    cx.issue('copy', valid, op('greater', depth, work.constant(0.)))
    primary = (valid, op('offset', op('neg', depth), float(margin)),
               op('sub', work.join(witness[3:6]), op('scale', delta, .5)), work.own(_frame(cx, unit)))
    if multiccd:
        manifold = _manifold(cx, pair, valid, tuple(unit.cols(idx) for idx in range(3)), witness[6:], float(margin))
    else:
        manifold = (cx.temp(3, 4), cx.temp(1, 1, nl.int32), *(cx.temp(1, 3) for _ in range(3)))
        for tile in manifold:
            cx.issue('fill', tile, tile, 0.)
    work.keep(*primary)
    return primary, *manifold


def build(m=None, G=1, *, geom_size, margin=0., **options):
    """Replay a pair through the cap-slot writer on a private four-row table."""
    cx = _conv.Context(G)
    pos, mat = cx.temp(2, 3), cx.temp(2, 9)
    inputs = emit(cx, pos, mat, geom_size, margin=margin, **options)
    tables = tuple(cx.temp(4, width) for width in (1, 3, 9))
    threshold = cx.temp(1, 1)
    cx.issue('fill', threshold, threshold, float(margin))
    _native_cap_slots.emit(cx, *tables, (0, 4), *inputs, threshold)
    _math._release(cx, *inputs[0], *inputs[1:], threshold)
    valid = cx.temp(4, 1, nl.int32)
    cx.issue('lt', valid, tables[0], CONTACT_INACTIVE_DIST)
    ports = tuple(tile.slot for tile in (valid, *tables))
    ops, shapes, types = tuple(cx.ops), tuple(cx.shapes), tuple(cx.dtypes)

    @nki.jit
    def kernel(geom_xpos, geom_xmat):
        slots = [nl.ndarray(shape, types[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=geom_xpos)
        nisa.dma_copy(dst=slots[1], src=geom_xmat)
        execute_ops(slots, ops)
        results = []
        for port in ports:
            field = nl.ndarray(shapes[port], types[port], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[port])
            results.append(field)
        return tuple(results)

    cx.instructions['DMA'] += 2 + len(ports)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel, shapes[:2])
