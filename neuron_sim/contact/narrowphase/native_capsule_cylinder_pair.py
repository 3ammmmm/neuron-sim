# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis, static loops; specialized simplex, EPA and edge clipping.
"""Pair-local native witnesses and closed-edge clipping in cylinder coordinates."""

from itertools import combinations
from math import cos, pi, sin

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _column, _frame
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="native_capsule_cylinder_pair",
    summary="Native convex contacts of one capsule and cylinder pair, up to two per pair.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_native_capsule_cylinder_pair', ('geom_xpos', 'geom_xmat'),
                  ('cand_valid', 'cand_dist', 'cand_pos', 'cand_frame'))


def _loop(slots, iterations, ops):
    def step(index):
        execute_ops(slots, ops)
    nl.fori_loop(0, iterations, step, unroll=False)


def _deep_branch(slots, flag, active, ops):
    nisa.tensor_partition_reduce(dst=flag[:1], data=active, op=nl.max)
    nisa.tensor_reduce(dst=flag[32:33, :1], data=flag[:1], axis=(1, 2, 3), op=nl.max)
    nl.if_else(nisa.scalar_load(flag[32:33, :1]), lambda: execute_ops(slots, ops))


def execute_ops(slots, ops):
    """Lower a fused Context, including the device-side GJK and EPA loops."""
    for op, dest, left, right in ops:
        if op == 'ccd_loop':
            _loop(slots, left, right)
        elif op == 'ccd_if':
            _deep_branch(slots, _conv._view(slots, dest), _conv._view(slots, left), right)
        elif op == 'ccd_ids':
            dst = _conv._view(slots, dest)
            nisa.iota(dst=dst, pattern=[[0, dst.shape[1]], [1, dst.shape[3]]])
        elif op == 'ccd_gather':
            for group in range(slots[dest[0]].shape[1]):
                nisa.nc_n_gather(dst=slots[dest[0]][:, group, dest[1], dest[3]:dest[4]],
                                 data=slots[left[0]][:, group, left[1], left[3]:left[4]],
                                 indices=slots[right[0]][:, group, right[1], right[3]:right[4]])
        elif op == 'ccd_scan':
            for group in range(slots[dest[0]].shape[1]):
                nisa.tensor_tensor_scan(dst=slots[dest[0]][:, group, 0, :], data0=slots[left[0]][:, group, 0, :],
                                        data1=slots[right[0]][:, group, 0, :], initial=0., op0=nl.multiply, op1=nl.add)
        else:
            _convex.execute_ops(slots, ((op, dest, left, right),))


class _Geometry(_convex._Work):
    def custom(self, op, dest, left=None, right=None, engine='Vector', count=1):
        self.cx.ops.append((op, dest.ref(), left.ref() if left is not None else None,
                            right.ref() if isinstance(right, _conv.Tile) else right))
        self.cx.instructions[engine] += count
        return dest

    def ids(self, width):
        return self.custom('ccd_ids', self.temp(1, width, nl.uint32), engine='GpSimd')

    def gather(self, tile, index):
        """Read tile[index] per lane; an index outside [0, width) reads 0.

        A NaN score row makes max8/nc_find_index8 return the all-ones "not found" index, and a row of -inf scores
        can pick a pad column past the source width. The gather instruction only accepts indices inside the
        source row, and lanes of one partition share it, so such an index is replaced by 0 before the gather
        and its result is zeroed after it. In-range indices are unchanged.
        """
        inside = self.op('lt', index, float(tile.shape[1]))
        safe = self.choose(inside, index, 0.)
        integer = self.temp(*index.shape, nl.uint32)
        self.cx.issue('copy', integer, safe)
        gathered = self.custom('ccd_gather', self.temp(*index.shape), tile, integer, 'GpSimd', self.cx.G)
        result = self.choose(inside, gathered, 0.)
        for scratch in (inside, safe, integer, gathered):
            self.owned.remove(scratch)
            self.cx.release(scratch)
        return result

    def unit(self, components):
        square = self.dotv(components, components)
        safe = self.op('ge', square, 1e-30)
        inverse = self.own(emit_rsqrt(self.cx, self.choose(safe, square, 1.)))
        return tuple(self.choose(safe, self.op('mul', val, inverse), float(idx == 0))
                     for idx, val in enumerate(components))

    def constant(self, value):
        tile = self.temp(1, 1)
        self.cx.issue('fill', tile, tile, float(value))
        return tile

    def table(self, values):
        tile = self.temp(1, len(values))
        for col, value in enumerate(values):
            self.cx.issue('fill', tile.cols(col), tile.cols(col), float(value))
        return tile

    def sign(self, value):
        return self.op('offset', self.op('scale', self.op('ge', value, 0.), 2.), -1.)

    def length(self, first, second):
        square = self.op('add', self.op('mul', first, first), self.op('mul', second, second))
        positive = self.op('ge', square, 2.**-126)
        safe = self.choose(positive, square, 1.)
        inv = self.choose(positive, self.own(emit_rsqrt(self.cx, safe)), 0.)
        return self.op('mul', square, inv), inv

    def inverse(self, value):
        mask = self.op('ge', self.op('abs', value), 2.**-126)
        return self.own(emit_recip_or(self.cx, value, mask, 0.))

    def minimum(self, values):
        result = self.temp(1, 1)
        self.cx.issue('min_cols', result, values)
        return result

    def dotv(self, left, right):
        terms = [self.op('mul', first, second) for first, second in zip(left, right, strict=True)]
        return self.op('add', self.op('add', terms[0], terms[1]), terms[2])

    def crossv(self, left, right):
        return tuple(self.op('sub', self.op('mul', left[(idx+1) % 3], right[(idx+2) % 3]),
                             self.op('mul', left[(idx+2) % 3], right[(idx+1) % 3])) for idx in range(3))

    def along(self, base, amount, direction):
        return tuple(self.op('add', val, self.op('mul', amount, component))
                     for val, component in zip(base, direction, strict=True))


def _closest(work, vertices, active):
    """Project onto all live simplex features; select barycentrics as a unit."""
    op = work.op
    pairs, triples = tuple(combinations(range(4), 2)), tuple(combinations(range(4), 3))
    topology = tuple(combinations(range(4), 1)), pairs, triples, ((0, 1, 2, 3),)

    def column(tile, choices, offset):
        return work.own(_math._join(work.cx, *(tile.cols(face[offset]) for face in choices)))

    def diff(left, right):
        return tuple(op('sub', val, alt) for val, alt in zip(left, right, strict=True))

    points, weights, allowed = [vertices], [(op('fill', active, 1.),)], [active]
    for size, choices in enumerate(topology[1:], 2):
        corners = [tuple(column(coord, choices, idx) for coord in vertices) for idx in range(size)]
        flags = [column(active, choices, idx) for idx in range(size)]
        if size == 2:
            edge = diff(corners[1], corners[0])
            weight = op('mul', op('neg', work.dotv(corners[1], edge)), work.inverse(work.dotv(edge, edge)))
            bary = (op('neg', weight), op('offset', weight, 1.))
            point = work.along(corners[1], weight, edge)
        elif size == 3:
            edge, other = diff(corners[1], corners[0]), diff(corners[2], corners[0])
            normal = work.crossv(diff(corners[2], corners[1]), edge)
            inverse = work.inverse(work.dotv(normal, normal))
            param = op('mul', work.dotv(normal, corners[1]), inverse)
            point = tuple(op('mul', val, param) for val in normal)
            offset = diff(point, corners[0])
            second = op('mul', work.dotv(work.crossv(other, offset), normal), inverse)
            third = op('mul', work.dotv(work.crossv(offset, edge), normal), inverse)
            bary = (op('offset', op('neg', op('add', second, third)), 1.), second, third)
        else:
            first, second, third = (diff(val, corners[3]) for val in corners[:3])
            offset = tuple(op('neg', val) for val in corners[3])
            area = work.crossv(second, third)
            inverse = work.inverse(work.dotv(first, area))
            bary = tuple(op('mul', val, inverse) for val in (work.dotv(offset, area),
                         work.dotv(first, work.crossv(offset, third)), work.dotv(first, work.crossv(second, offset))))
            bary += (op('offset', op('neg', op('add', op('add', bary[0], bary[1]), bary[2])), 1.),)
            point = (work.constant(0.),) * 3
        mask = flags[0]
        for flag in (*flags[1:], *(op('greater', val, work.constant(0.)) for val in bary)):
            mask = op('mul', mask, flag)
        allowed.append(mask)
        points.append(point)
        weights.append(bary)

    scores = [work.choose(mask, op('neg', work.dotv(point, point)), -3.4e38)
              for point, mask in zip(points, allowed, strict=True)]
    index = work.index(work.own(_math._join(work.cx, *scores)))
    winner = work.equal(index, work.ramp(15))
    direction = tuple(work.sum(op('mul', winner, work.own(_math._join(work.cx, *(p[idx] for p in points)))))
                      for idx in range(3))
    result = work.temp(1, 4)
    zero = work.constant(0.)
    for vertex in range(4):
        components = [bary[face.index(vertex)].cols(col) if vertex in face else zero
                      for faces, bary in zip(topology, weights, strict=True) for col, face in enumerate(faces)]
        table = work.own(_math._join(work.cx, *components))
        work.cx.issue('copy', result.cols(vertex), work.sum(op('mul', table, winner)))
    return result, direction


def _support(work, center, axis, radius, half, extent, direction, ball, margin):
    op = work.op
    param = op('scale', work.sign(work.dotv(axis, direction)), extent)
    cap = work.along(center, param, axis)
    _, inverse = work.length(*direction[:2])
    side = work.sign(op('neg', direction[2]))
    cylinder = (op('scale', op('mul', direction[0], inverse), -radius),
                op('scale', op('mul', direction[1], inverse), -radius), op('scale', side, half))
    if ball or margin:
        unit = work.unit(direction)
        cap = work.along(cap, work.constant(ball + .5 * margin), unit)
        if margin:
            cylinder = work.along(cylinder, work.constant(-.5 * margin), unit)
    delta = tuple(op('sub', val, alt) for val, alt in zip(cap, cylinder, strict=True))
    return delta, cap, side, param


def _gjk(cx, center, axis, radius, half, extent, cutoff, tolerance, iterations, inflate=None):
    """Reduced (line/disk-barrel) support pair in a rolled device loop."""
    work = _Geometry(cx)
    op = work.op
    coords = tuple(work.temp(1, 4) for _ in range(5 if inflate is None else 7))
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
    vertex, cap, side, param = _support(work, center, axis, radius, half, extent,
                                        tuple(op('neg', val) for val in direction), *(inflate or (0., 0.)))
    square = work.dotv(direction, direction)
    lower = work.dotv(direction, vertex)
    outside = op('mul', op('greater', lower, work.constant(0.)),
                 op('ge', op('sub', op('mul', lower, lower), op('scale', square, cutoff ** 2)), 0.))
    cx.issue('copy_if', separated, work.constant(1.), op('mul', live, outside))
    stop = op('mul', op('le', initial, 0.), op('lt', op('sub', square, lower), .5 * tolerance ** 2))
    cx.issue('copy_if', live, work.constant(0.), op('ge', op('add', stop, outside), 1.))
    vacant = op('le', active, 0.)
    insert = op('mul', live, work.equal(work.index(vacant), work.ramp(4)))
    support = (*vertex, param, side) if inflate is None else (*vertex, *cap, side)
    for tile, value in zip(coords, support, strict=True):
        cx.issue('copy_if', tile, work.expand(value, (1, 4)), insert)
    new, point = _closest(work, coords[:3], op('add', active, insert))
    cx.issue('copy_if', weights, new, work.expand(live, (1, 4)))
    for target, value in zip(direction, point, strict=True):
        cx.issue('copy_if', target, value, live)
    same = op('mul', op('le', initial, 0.), op('le', op('abs', op('sub', work.dotv(point, point), square)), 0.))
    full = op('ge', work.sum(op('greater', weights, work.constant(0.))), 4.)
    limit = (work.choose(op('ge', work.sum(op('greater', weights, work.constant(0.))), 2.),
                         work.constant(tolerance ** 2), 1e-30) if inflate else work.constant(1e-30))
    tiny = op('greater', limit, work.dotv(point, point))
    cx.issue('copy_if', live, work.constant(0.), op('ge', op('add', same, op('add', tiny, full)), 1.))
    body = tuple(cx.ops[start:])
    cx.ops[start:] = [('ccd_loop', None, iterations, body)]
    work.keep(*coords, weights, separated)
    if inflate:
        active = op('greater', weights, work.constant(0.))
        count = work.choose(separated, work.constant(0.), work.sum(active))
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
    diff = tuple(work.sum(op('mul', weights, val)) for val in coords[:3])
    param = work.sum(op('mul', weights, coords[3]))
    vec = work.own(_math._join(cx, *diff))
    unit, length = map(work.own, _math.emit_normalize3(cx, vec))
    upper = work.sum(op('mul', op('greater', weights, work.constant(0.)), op('ge', coords[4], 0.)))
    lower = work.sum(op('mul', op('greater', weights, work.constant(0.)), op('lt', coords[4], 0.)))
    side = op('sub', op('le', lower, 0.), op('le', upper, 0.))
    work.keep(unit, length, param, side, separated)
    return unit, length, param, side, separated


def _find(work, data, queries):
    """Look up independent groups of eight edge keys or prefix ranks per lane."""
    result = work.temp(*queries.shape, nl.uint32)
    for start in range(0, queries.shape[1], 8):
        work.extra('find8', result.cols(start, 8), data, queries.cols(start, 8))
    return work.op('copy', result)


def _epa(cx, center, axis, sizes, simplex, count, margin, tolerance, iterations):
    """Expand the native enclosing polytope; store shared vertices only once."""
    work = _Geometry(cx)
    op = work.op
    radius, half, extent, ball = sizes
    iterations = min(iterations, 1000)
    width = 5 + iterations
    capacity = ((2 * width + 7) // 8) * 8
    zero = work.constant(0.)

    def diff(first, second):
        return tuple(op('sub', val, alt) for val, alt in zip(first, second, strict=True))

    def support(direction):
        delta, cap, side, _ = _support(work, center, axis, radius, half, extent, direction, ball, margin)
        return (*delta, *cap, side)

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
        direction = pick(two, equator, normal if idx == 4 else tuple(op('neg', val) for val in normal))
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
    witness = tuple(work.constant(0.) for _ in range(7))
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
    same = op('mul', work.equal(chosen[0][6], chosen[1][6]), work.equal(chosen[0][6], chosen[2][6]))
    cx.issue('copy_if', witness[6], op('mul', chosen[0][6], same), live)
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


def _clip(work, center, axis, extent, radius, half, margin, cap, side, eligible):
    """Intersect the directed two-edge loop with all sixteen cap half-planes."""
    op = work.op
    shift = tuple(op('sub', val, origin) for val, origin in zip(cap, center, strict=True))
    anchor = work.along(cap, op('neg', work.dotv(axis, shift)), axis)
    angles = [(col + .5) * pi / 8 for col in range(16)]
    cosine, sine = work.table([cos(val) for val in angles]), work.table([sin(val) for val in angles])
    along = op('add', op('mul', cosine, axis[0]), op('mul', sine, axis[1]))
    offset = op('add', op('mul', cosine, anchor[0]), op('mul', sine, anchor[1]))
    slack = op('offset', op('neg', offset), radius * cos(pi / 16))
    bound = op('mul', slack, work.inverse(along))
    hi = work.minimum(work.choose(op('ge', along, 2.**-126), bound, extent))
    lo = op('neg', work.minimum(work.choose(op('le', along, -2.**-126), op('neg', bound), extent)))
    lo = work.choose(op('lt', lo, -extent), work.constant(-extent), lo)
    hi = work.choose(op('le', hi, extent), hi, extent)
    parallel = op('mul', op('le', op('abs', along), 0.), op('lt', slack, -1e-15))
    inside = op('mul', op('le', work.sum(parallel), 0.), op('le', op('sub', lo, hi), 0.))
    eligible = op('mul', op('mul', eligible, inside), op('lt', op('abs', axis[2]), .0888))
    records = []
    for param, clipped in ((lo, op('greater', lo, work.constant(-extent))), (hi, op('lt', hi, extent))):
        point = work.along(anchor, param, axis)
        depth = op('offset', op('mul', point[2], side), -half)
        valid = op('mul', eligible, op('le', depth, .5 * margin))
        mid_z = op('add', point[2], op('mul', side, op('scale', op('offset', depth, -.5 * margin), -.5)))
        records.append((valid, clipped, op('offset', depth, .5 * margin), (*point[:2], mid_z)))
    return records, side


def emit(cx, geom_xpos, geom_xmat, geom_size, margin=0., multiccd=True, ccd_tolerance=1e-6, ccd_iterations=35):
    """Borrow capsule-first pair tiles [P,G,2,3/9] and static sizes. No DMA.

    Return valid (int32), distance, world position and row-major frame in two
    caller-owned local slots, or one when multiccd is disabled. Pass the
    effective detection margin, not the post-compaction inclusion threshold.
    Lower the caller's combined operation stream with execute_ops.
    """
    work = _Geometry(cx)
    op = work.op
    ball, extent = map(float, geom_size[0][:2])
    radius, half = map(float, geom_size[1][:2])
    rotation = geom_xmat.rows(1, 1)
    origin = geom_xpos.rows(1, 1)
    offset = op('sub', geom_xpos.rows(0, 1), origin)
    local = work.own(_math.emit_mat_t_vec(cx, rotation, offset))
    pole = work.own(_column(cx, geom_xmat.rows(0, 1), 2))
    axis_tile = work.own(_math.emit_mat_t_vec(cx, rotation, pole))
    axis, center = (tuple(tile.cols(col) for col in range(3)) for tile in (axis_tile, local))
    work.keep(local, axis_tile)
    unit, length, axial, feature, separated = map(work.own, _gjk(
        cx, center, axis, radius, half, extent, ball + margin, float(ccd_tolerance), int(ccd_iterations)))
    normal = tuple(unit.cols(idx) for idx in range(3))
    deep = op('mul', op('le', length, float(ccd_tolerance)), op('le', separated, 0.))
    side = feature
    primary = op('offset', length, -ball)
    segment = work.along(center, axial, axis)
    point = work.along(segment, op('scale', op('offset', length, ball), -.5), normal)
    cap = work.along(segment, work.constant(-ball - .5 * margin), normal)
    facing = tuple(op('neg', val) for val in normal)
    flags = work.temp(1, 1, nl.int32)
    saved = (local, axis_tile, deep, flags, primary, separated, *cap, *point, *facing, side)
    work.keep(*saved)
    start = len(cx.ops)
    simplex, count = _gjk(cx, center, axis, radius, half, extent, 0., float(ccd_tolerance), int(ccd_iterations),
                          inflate=(ball, margin))
    witness = tuple(map(work.own, _epa(cx, center, axis, (radius, half, extent, ball), simplex, count,
                                       margin, float(ccd_tolerance), int(ccd_iterations))))
    _math._release(cx, *simplex, count)
    vec = work.own(_math._join(cx, *witness[:3]))
    direction, penetration = map(work.own, _math.emit_normalize3(cx, vec))
    cx.issue('copy_if', primary, op('offset', op('neg', penetration), margin), deep)
    cx.issue('copy_if', side, witness[6], deep)
    for idx in range(3):
        midpoint = op('sub', witness[3+idx], op('scale', witness[idx], .5))
        cx.issue('copy_if', point[idx], midpoint, deep)
        cx.issue('copy_if', cap[idx], witness[3+idx], deep)
        cx.issue('copy_if', facing[idx], direction.cols(idx), deep)
    body = tuple(cx.ops[start:])
    cx.ops[start:] = [('ccd_if', flags.ref(), deep.ref(), body)]
    work.keep(*saved)
    valid = op('mul', op('lt', primary, float(margin)), op('le', separated, 0.))
    records = [(valid, primary, point, facing)]
    if multiccd:
        axial_delta = op('scale', op('sub', point[2], cap[2]), 2.)
        eligible = op('greater', op('mul', side, axial_delta), work.constant(1e-15))
        (left, right), side = _clip(work, center, axis, extent, radius, half, margin, cap, side, eligible)
        any_clip = op('mul', valid, op('ge', op('add', left[0], right[0]), 1.))
        two = op('ge', op('add', op('mul', left[0], op('offset', left[1], 1.)),
                          op('mul', right[0], op('offset', right[1], 1.))), 2.)
        cap_normal = (work.constant(0.), work.constant(0.), op('neg', side))
        records = []
        for index, (first, other) in enumerate(((left, right), (right, left))):
            distance = work.choose(first[0], first[2], other[2])
            contact = tuple(work.choose(first[0], val, alt) for val, alt in zip(first[3], other[3], strict=True))
            selected_normal = tuple(work.choose(any_clip, val, alt)
                                    for val, alt in zip(cap_normal, facing, strict=True))
            records.append((valid if not index else op('mul', any_clip, two), work.choose(any_clip, distance, primary),
                            tuple(work.choose(any_clip, val, alt) for val, alt in zip(contact, point, strict=True)),
                            selected_normal))
    count = len(records)
    outputs = (cx.temp(count, 1, nl.int32), *(cx.temp(count, width) for width in (1, 3, 9)))
    for slot, (mask, dist, pos, direction) in enumerate(records):
        pos = work.own(_math.emit_mat_vec(cx, rotation, work.own(_math._join(cx, *pos))))
        unit = work.own(_math.emit_mat_vec(cx, rotation, work.own(_math._join(cx, *direction))))
        frame = work.own(_frame(cx, unit))
        cx.issue('copy', outputs[0].rows(slot, 1), mask)
        for target, value in zip(outputs[1:], (dist, op('add', origin, pos), frame), strict=True):
            cx.issue('copy', target.rows(slot, 1), work.choose(mask, value, 0.))
    work.keep()
    return outputs


def build(m=None, G=1, *, geom_size, **options):
    """Standalone pair tensor ports for replay; does not register a segment."""
    cx = _conv.Context(G)
    pos, mat = cx.temp(2, 3), cx.temp(2, 9)
    ports = tuple(tile.slot for tile in emit(cx, pos, mat, geom_size, **options))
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
