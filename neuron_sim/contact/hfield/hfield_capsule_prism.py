# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: single-prism projections and deep contact support mapping.
"""Zero-margin capsule contact before heightfield pair selection."""

from itertools import combinations

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.contact.convex_ccd.convex.kernel import _Work
from neuron_sim.contact.convex_ccd.convex_sat.kernel import _range
from neuron_sim.contact.hfield.hfield_box_prism import _columns, _gather, _unit
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _frame
from neuron_sim.contact.narrowphase.native_capsule_cylinder_pair import _closest, _find, _Geometry, execute_ops
from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="hfield_capsule_prism",
    summary="Zero-margin contact record of one height-field prism against one capsule.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('hfield_capsule_prism', ('prism', 'origin', 'rotation', 'size', 'center', 'capsule_mat'),
                  ('valid', 'dist', 'pos', 'frame'))


def _support(work, poses, direction):
    _, vertices, half, center, radius = poses
    unit = work.unit(direction)
    index = work.index(work.dotv(vertices, unit))
    sign = work.choose(work.op('le', work.dotv(half, unit), 0.), work.constant(1.), -1.)
    point = tuple(work.gather(tile, index) for tile in vertices)
    end = work.along(tuple(center.cols(dim) for dim in range(3)), sign, half)
    surface = work.along(end, work.op('neg', radius), unit)
    delta = tuple(work.op('sub', left, right) for left, right in zip(point, surface, strict=True))
    middle = tuple(work.op('scale', work.op('add', left, right), .5)
                   for left, right in zip(point, surface, strict=True))
    return *delta, *middle


def _gjk(cx, poses, tolerance, iterations):
    work = _Geometry(cx)
    op = work.op
    delta = op('sub', poses[0], poses[3])
    center = tuple(delta.cols(idx) for idx in range(3))
    coords = tuple(work.temp(1, 4) for _ in range(6))
    weights = work.temp(1, 4)
    for tile in (*coords, weights):
        cx.issue('fill', tile, tile, 0.)
    live, separated = work.constant(1.), work.constant(0.)
    direction = tuple(op('copy', val) for val in center)
    coincident = op('lt', work.dotv(direction, direction), 1e-30)
    cx.issue('copy_if', direction[0], work.constant(1.), coincident)
    work.keep(*coords, weights, live, separated, *direction)
    start = len(cx.ops)
    active = op('greater', weights, work.constant(0.))
    initial = op('le', work.sum(active), 0.)
    support = _support(work, poses, tuple(op('neg', val) for val in direction))
    vertex = support[:3]
    square = work.dotv(direction, direction)
    lower = work.dotv(direction, vertex)
    outside = op('greater', lower, work.constant(0.))
    cx.issue('copy_if', separated, work.constant(1.), op('mul', live, outside))
    stop = op('mul', op('le', initial, 0.), op('lt', op('sub', square, lower), .5 * tolerance ** 2))
    cx.issue('copy_if', live, work.constant(0.), op('ge', op('add', stop, outside), 1.))
    vacant = op('le', active, 0.)
    insert = op('mul', live, work.equal(work.index(vacant), work.ramp(4)))
    for tile, value in zip(coords, support, strict=True):
        cx.issue('copy_if', tile, work.expand(value, (1, 4)), insert)
    new, point = _closest(work, coords[:3], op('add', active, insert))
    cx.issue('copy_if', weights, new, work.expand(live, (1, 4)))
    for target, value in zip(direction, point, strict=True):
        cx.issue('copy_if', target, value, live)
    same = op('mul', op('le', initial, 0.), op('le', op('abs', op('sub', work.dotv(point, point), square)), 0.))
    full = op('ge', work.sum(op('greater', weights, work.constant(0.))), 4.)
    limit = work.choose(op('ge', work.sum(op('greater', weights, work.constant(0.))), 2.),
                        work.constant(tolerance ** 2), 1e-30)
    tiny = op('greater', limit, work.dotv(point, point))
    cx.issue('copy_if', live, work.constant(0.), op('ge', op('add', same, op('add', tiny, full)), 1.))
    body = tuple(cx.ops[start:])
    cx.ops[start:] = [('ccd_loop', None, iterations, body)]
    work.keep(*coords, weights, separated, *direction)
    active = op('greater', weights, work.constant(0.))
    count = work.sum(active)
    residual = work.dotv(direction, direction)
    support = _support(work, poses, tuple(op('neg', val) for val in direction))
    enclosed = op('ge', count, 4.)
    close = op('le', residual, tolerance ** 2)
    plane_ok = op('le', work.dotv(direction, support[:3]), 0.)
    touching = op('ge', op('add', plane_ok, op('lt', residual, 1e-30)), 1.)
    hit = op('ge', op('add', enclosed, op('mul', close, touching)), 1.)
    count = work.choose(op('mul', hit, op('le', separated, 0.)), count, 0.)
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


def _epa(cx, poses, simplex, count, tolerance, iterations):
    """Expand the native enclosing polytope; store shared vertices only once."""
    work = _Geometry(cx)
    op = work.op
    iterations = min(iterations, 1000)
    width = 5 + iterations
    capacity = ((2 * width + 7) // 8) * 8
    zero = work.constant(0.)

    def diff(first, second):
        return tuple(op('sub', val, alt) for val, alt in zip(first, second, strict=True))

    def support(direction):
        return _support(work, poses, direction)

    def pick(mask, first, second):
        return tuple(work.choose(mask, val, alt) for val, alt in zip(first, second, strict=True))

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
        direction = pick(two, equator, normal if idx == 3 else tuple(op('neg', val) for val in normal))
        fields = support(direction)
        mask = op('mul', op('le', count, float(idx)), op('lt', count, 4.))
        for tile, val in zip(verts, fields, strict=True):
            cx.issue('copy_if', tile.cols(idx), val, mask)
        cross = work.crossv(line, equator)
        rotated = tuple(op('add', op('scale', val, -.5), op('scale', orth, .86602540378))
                        for val, orth in zip(equator, cross, strict=True))
        equator = work.along(rotated, op('scale', work.dotv(line, equator), 1.5), line)
        work.keep(*verts, zero, *normal, *line, two, *equator)

    work.keep(*verts, zero, count)
    initial = tuple(combinations(range(5), 3))
    faces = [work.temp(1, capacity) for _ in range(3)]
    for corner, tile in enumerate(faces):
        cx.issue('fill', tile, tile, 0.)
        cx.issue('copy', tile.cols(0, len(initial)), work.table([face[corner] for face in initial]))
    corners = [tuple(work.gather(val, idx) for val in verts[:3]) for idx in faces]
    normal = work.crossv(diff(corners[1], corners[0]), diff(corners[2], corners[0]))
    positive, negative = zero, zero
    four = work.equal(count, work.constant(4.))
    center = tuple(work.choose(four, op('scale', work.sum(val.cols(0, 4)), .25),
                               op('scale', work.sum(val.cols(0, 5)), .2)) for val in verts[:3])
    seed = (*verts, *faces, zero, four, *normal, *corners[0], *center, count)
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
    state = (*verts, *faces, active, floor, upper, live, cursor, *witness, vramp, ranks, zero, *center)
    work.keep(*state)
    start = len(cx.ops)
    corners = [tuple(work.gather(val, idx) for val in verts[:3]) for idx in faces]
    edge, other = diff(corners[1], corners[0]), diff(corners[2], corners[0])
    normal = work.unit(work.crossv(edge, other))
    plane = work.dotv(normal, corners[0])
    outward = work.dotv(normal, diff(corners[0], center))
    sign = work.sign(outward)
    normal = tuple(op('mul', sign, val) for val in normal)
    planes = op('abs', plane)
    signed = op('mul', plane, sign)
    work.keep(*state, *normal, planes, signed, outward)
    eligible = op('mul', active, op('ge', op('sub', planes, floor), 0.))
    best = work.index(work.choose(eligible, op('neg', planes), -3.4e38))
    depth = work.gather(planes, best)
    keep = op('mul', work.gather(eligible, best), op('le', op('sub', depth, upper), 0.))
    keep = op('mul', keep, op('greater', depth, zero))
    cx.issue('mul', live, live, keep)
    direction = tuple(work.gather(val, best) for val in normal)
    fields = support(direction)
    bound = work.dotv(direction, fields[:3])
    first_iteration = work.equal(cursor, work.constant(5.))
    bad_seed = op('mul', first_iteration, op('lt', op('sub', bound, depth), -tolerance))
    cx.issue('mul', live, live, op('le', bad_seed, 0.))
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
    cx.issue('copy_if', witness[6], depth, live)
    cx.issue('mul', live, live, op('ge', op('sub', bound, depth), tolerance))
    cx.issue('copy', floor, depth)
    cx.issue('copy_if', upper, bound, op('greater', upper, bound))
    advance = op('mul', planes, op('sub', work.dotv(normal, fields[:3]), signed))
    threshold = op('scale', work.choose(op('ge', planes, 1.), planes, 1.), 1e-15)
    visible = op('mul', active, op('greater', advance, threshold))
    mask = work.expand(work.equal(vramp, cursor), (1, width))
    for tile, val in zip(verts, fields, strict=True):
        cx.issue('copy_if', tile, work.expand(val, (1, width)), mask)
    work.keep(*state, visible, outward)

    flipped = op('lt', outward, 0.)
    second = work.choose(flipped, faces[2], faces[1])
    third = work.choose(flipped, faces[1], faces[2])
    starts = work.own(_math._join(cx, faces[0], second, third))
    ends = work.own(_math._join(cx, second, third, faces[0]))
    visible3 = work.own(_math._join(cx, visible, visible, visible))
    keys = work.choose(visible3, op('add', op('scale', starts, width), ends), -1.)
    reverse = work.choose(visible3, op('add', op('scale', ends, width), starts), -2.)
    horizon = op('mul', visible3, op('ge', _find(work, keys, reverse), float(3 * capacity)))
    keep = work.own(_math._join(cx, op('sub', active, visible), horizon))
    work.keep(*state, starts, ends, keep)
    ones = op('fill', keep, 1.)
    prefix = work.custom('ccd_scan', work.temp(*keep.shape), ones, keep, count=cx.G)
    packed = _find(work, work.choose(keep, prefix, -1.), ranks)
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


def _residual(work, delta, edge):
    square = work.dot(edge, edge)
    inverse = work.own(emit_recip(work.cx, work.choose(work.op('le', square, 0.),
                                                       work.op('fill', square, 1.), square)))
    ratio = work.op('mul', work.dot(delta, edge), inverse)
    ratio = work.extra('clamp01', work.temp(*ratio.shape), ratio)
    return work.op('sub', delta, work.op('mul', edge, ratio))


def _axis(cx, vertices, half, faces, starts, edges):
    """Face and edge SAT for the core, plus Voronoi directions for rounded features."""
    work = _Work(cx)
    opposite = work.op('neg', half)
    candidates = _columns(work, faces, work.cross(edges, half),
                          _residual(work, work.op('sub', half, starts), edges),
                          _residual(work, work.op('sub', opposite, starts), edges),
                          _residual(work, work.op('sub', vertices, opposite), work.op('scale', half, 2.)))
    axes, live = _unit(work, candidates)
    work.keep(axes, live)
    low, high = (work.own(tile) for tile in _range(cx, axes, vertices))
    forward = work.op('neg', high)
    reverse = work.op('greater', low, forward)
    gap = work.op('sub', work.choose(reverse, low, forward), work.op('abs', work.dot(axes, half)))
    scores = work.choose(live, gap, -3.4e38)
    index = work.index(scores)
    ramp = work.ramp(scores.shape[1])
    normal = work.point(work.choose(reverse, work.op('neg', axes), axes), index, ramp)
    distance = work.point(scores, index, ramp)
    work.keep(normal, distance)
    return normal, distance


def _witness(work, half, normal, gap, faces, origins):
    """For parallel supports, clip the translated core and take the interval midpoint."""
    shift = work.op('mul', normal, gap)
    slope = work.dot(half, faces)
    nonzero = work.op('greater', work.op('abs', slope), work.op('fill', slope, 1e-8))
    inverse = work.own(emit_recip(work.cx, work.choose(nonzero, slope, 1.)))
    bounds = work.op('mul', work.dot(work.op('add', origins, shift), faces), inverse)
    limits = []
    for sign in (1., -1.):
        entering = work.op('lt', work.op('scale', slope, sign), -1e-8)
        values = work.choose(entering, work.op('scale', bounds, -sign), 1.)
        limit = work.temp(1, 1)
        work.cx.issue('min_cols', limit, values)
        limits.append(limit)
    middle = work.op('scale', work.op('sub', limits[1], limits[0]), .5)
    projection = work.dot(half, normal)
    endpoint = work.choose(work.op('lt', projection, 0.), work.op('fill', projection, 1.), -1.)
    param = work.choose(work.op('le', work.op('abs', projection), 1e-6), middle, endpoint)
    return work.op('mul', half, param)


def emit(cx, prism, origin, rotation, size, center, capsule_mat, *, ccd_iterations=35, ccd_tolerance=1e-6):
    """Borrow local CCW bottom/top columns and world poses. Return four owned tiles."""
    work = _Work(cx)
    relative = work.op('sub', center, origin)
    rotated = [work.op('mul', rotation.cols(dim), prism.rows(dim, 1)) for dim in range(3)]
    oriented = work.op('add', work.op('add', *rotated[:2]), rotated[2])
    vertices = work.op('sub', oriented, relative)
    half = work.op('mul', capsule_mat.cols(2), size.rows(1, 1))
    radius = size.rows(0, 1)
    starts = _gather(work, vertices, (0, 1, 2, 3, 4, 5, 0, 1, 2))
    ends = _gather(work, vertices, (1, 2, 0, 4, 5, 3, 3, 4, 5))
    edges = work.op('sub', ends, starts)
    faces, _ = _unit(work, _columns(work, work.cross(edges.cols(1), edges.cols(0)),
                                     work.cross(edges.cols(3), edges.cols(4)),
                                     work.cross(edges.cols(0, 3), edges.cols(6, 3))))
    work.keep(vertices, half, starts, edges, faces, oriented)
    normal, gap = (work.own(tile) for tile in _axis(cx, vertices, half, faces, starts, edges))
    core = _witness(work, half, normal, gap, faces, _gather(work, vertices, (0, 3, 0, 1, 2)))
    offset = work.op('scale', work.op('add', gap, radius), .5)
    pos = work.op('add', center, work.op('sub', core, work.op('mul', normal, offset)))
    dist = work.op('sub', gap, radius)
    work.keep(oriented, half, normal, pos, dist, gap)
    world = work.op('add', origin, oriented)
    centroid = work.op('add', origin, work.op('scale', work.sum(oriented), 1. / 6.))
    points = tuple(world.rows(dim, 1) for dim in range(3))
    axis = tuple(half.rows(dim, 1) for dim in range(3))
    poses = (_columns(work, *(centroid.rows(dim, 1) for dim in range(3))), points, axis,
             _columns(work, *(center.rows(dim, 1) for dim in range(3))), radius)
    simplex, count = _gjk(cx, poses, ccd_tolerance, ccd_iterations)
    witness = _epa(cx, poses, simplex, count, ccd_tolerance, ccd_iterations)
    _math._release(cx, *simplex, count)
    deep = work.op('mul', work.op('le', gap, ccd_tolerance), work.op('lt', work.op('neg', witness[6]), 0.))
    cx.issue('copy_if', dist, work.op('neg', witness[6]), deep)
    for dim in range(3):
        cx.issue('copy_if', normal.rows(dim, 1), witness[dim], deep)
        cx.issue('copy_if', pos.rows(dim, 1), witness[dim + 3], deep)
    _math._release(cx, *witness)
    valid = work.temp(1, 1, nl.int32)
    cx.issue('lt', valid, dist, 0.)
    frame = work.temp(1, 9)
    _frame(cx, _columns(work, *(normal.rows(dim, 1) for dim in range(3))), frame)
    work.keep(valid, dist, pos, frame)
    return valid, dist, pos, frame


def build(m=None, G=1):
    cx = _conv.Context(G)
    inputs = [cx.temp(*shape) for shape in ((3, 6), (3, 1), (3, 3), (3, 1), (3, 1), (3, 3))]
    refs = tuple(tile.ref() for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(prism, origin, rotation, size, center, capsule_mat):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((prism, origin, rotation, size, center, capsule_mat)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        outputs = []
        for ref in refs:
            value = _conv._view(slots, ref)
            out = nl.ndarray(value.shape, value.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=value)
            outputs.append(out)
        return tuple(outputs)

    cx.instructions['DMA'] += len(inputs) + len(refs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)])
