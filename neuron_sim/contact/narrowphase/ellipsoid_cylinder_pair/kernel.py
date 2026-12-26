# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched support points; batched EPA face map; C -> NumPy, explicit environment axis, static loops;
#   specialized simplex, EPA and edge clipping.
"""Pair-local native CCD on runtime ellipsoid and cylinder geometry."""

from itertools import combinations

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.narrowphase import ellipsoid_cylinder_cap_gap as _ellipsoid_cylinder_cap_gap
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.native_capsule_cylinder_pair import _closest, _find, _Geometry, execute_ops
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _frame
from neuron_sim.types import Binding

BINDING = Binding('_ellipsoid_cylinder_pair', ('ell_pos', 'ell_mat', 'ell_size', 'cyl_pos', 'cyl_mat', 'cyl_size'),
                  ('valid', 'cand_dist', 'cand_pos', 'cand_frame'))


def _support(work, poses, direction):
    cx = work.cx
    ell_pos, ell_mat, ell_size, cyl_pos, cyl_mat, cyl_size = poses
    axis = work.own(_math._join(cx, *work.unit(direction)))
    ell_local = work.own(_math.emit_mat_t_vec(cx, ell_mat, axis))
    scaled = work.op('mul', ell_local, ell_size)
    unit = work.unit(tuple(scaled.cols(idx) for idx in range(3)))
    ell_point = work.op('mul', ell_size, work.own(_math._join(cx, *unit)))
    first = work.op('add', ell_pos, work.own(_math.emit_mat_vec(cx, ell_mat, ell_point)))
    cyl_local = work.op('neg', work.own(_math.emit_mat_t_vec(cx, cyl_mat, axis)))
    _, inverse = work.length(cyl_local.cols(0), cyl_local.cols(1))
    scale = work.op('mul', cyl_size.cols(0), inverse)
    radial = tuple(work.op('mul', cyl_local.cols(idx), scale) for idx in range(2))
    height = work.op('mul', work.sign(cyl_local.cols(2)), cyl_size.cols(1))
    cyl_point = work.own(_math._join(cx, *radial, height))
    second = work.op('add', cyl_pos, work.own(_math.emit_mat_vec(cx, cyl_mat, cyl_point)))
    delta = work.op('sub', first, second)
    midpoint = work.op('scale', work.op('add', first, second), .5)
    return tuple(tile.cols(idx) for tile in (delta, midpoint) for idx in range(3))


def _separated(work, poses, delta):
    """Test the axial and center-radial support intervals before seeding GJK."""
    cx = work.cx
    op = work.op
    cyl_local = work.own(_math.emit_mat_t_vec(cx, poses[4], delta))
    radial = op('copy', cyl_local)
    cx.issue('fill', radial.cols(2), radial.cols(2), 0.)
    radial = work.own(_math.emit_mat_vec(cx, poses[4], radial))
    cap_sign = work.sign(cyl_local.cols(2))
    valid, gap = _ellipsoid_cylinder_cap_gap.emit(cx, *poses, cap_sign)
    cx.release(valid)
    work.own(gap)
    axis = tuple(radial.cols(idx) for idx in range(3))
    support = _support(work, poses, tuple(op('neg', val) for val in axis))
    usable = op('ge', work.dotv(axis, axis), 1e-30)
    radial_gap = op('greater', work.dotv(axis, support[:3]), work.constant(0.))
    return op('add', op('greater', gap, work.constant(0.)), op('mul', usable, radial_gap))


def _gjk(cx, poses, tolerance, iterations):
    work = _Geometry(cx)
    op = work.op
    delta = op('sub', poses[0], poses[3])
    center = tuple(delta.cols(idx) for idx in range(3))
    outside = _separated(work, poses, delta)
    coords = tuple(work.temp(1, 4) for _ in range(6))
    weights = work.temp(1, 4)
    for tile in (*coords, weights):
        cx.issue('fill', tile, tile, 0.)
    live, separated = op('le', outside, 0.), op('ge', outside, 1.)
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
    seed = (*verts, *faces, zero, four, *normal, *corners[0], *center)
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
    for idx in range(3, 6):
        val = op('add', chosen[0][idx], op('mul', second, op('sub', chosen[1][idx], chosen[0][idx])))
        val = op('add', val, op('mul', third, op('sub', chosen[2][idx], chosen[0][idx])))
        cx.issue('copy_if', witness[idx], val, live)
    for idx, component in enumerate(direction):
        cx.issue('copy_if', witness[idx], component, live)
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


def emit(cx, ell_pos, ell_mat, ell_size, cyl_pos, cyl_mat, cyl_size, *, ccd_iterations=35, ccd_tolerance=1e-6):
    """Emit into a Context lowered by execute_ops; only valid lanes carry contact geometry.

    Borrow six pair-local pose/size tiles; return owned validity, distance, midpoint and frame.
    """
    poses = ell_pos, ell_mat, ell_size, cyl_pos, cyl_mat, cyl_size
    simplex, count = _gjk(cx, poses, ccd_tolerance, ccd_iterations)
    witness = _epa(cx, poses, simplex, count, ccd_tolerance, min(ccd_iterations, 1000))
    _math._release(cx, *simplex, count)
    normal = _math._join(cx, *witness[:3])
    frame = _frame(cx, normal)
    pos = _math._join(cx, *witness[3:6])
    dist = cx.binary('neg', witness[6])
    valid = cx.binary('lt', dist, 0.)
    _math._release(cx, normal, *witness)
    return valid, dist, pos, frame


def build(m=None, G=1):
    cx = _conv.Context(G)
    inputs = tuple(cx.temp(1, width) for width in (3, 9, 3, 3, 9, 3))
    options = {} if m is None else dict(ccd_iterations=int(m.opt.ccd_iterations),
                                        ccd_tolerance=float(m.opt.ccd_tolerance))
    ports = tuple(tile.slot for tile in emit(cx, *inputs, **options))
    ops, shapes, types = tuple(cx.ops), tuple(cx.shapes), tuple(cx.dtypes)

    @nki.jit
    def kernel(ell_pos, ell_mat, ell_size, cyl_pos, cyl_mat, cyl_size):
        slots = [nl.ndarray(shape, types[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        for idx, field in enumerate((ell_pos, ell_mat, ell_size, cyl_pos, cyl_mat, cyl_size)):
            nisa.dma_copy(dst=slots[idx], src=field)
        execute_ops(slots, ops)
        results = []
        for port in ports:
            field = nl.ndarray(shapes[port], types[port], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[port])
            results.append(field)
        return tuple(results)

    cx.instructions['DMA'] += len(inputs) + len(ports)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:len(inputs)])
