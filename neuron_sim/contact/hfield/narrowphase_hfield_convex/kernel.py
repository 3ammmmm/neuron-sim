# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c, src/engine/engine_collision_nonconvex.c, src/engine/engine_collision_driver.c (MuJoCo 4.1.0).
# Changes: batched prism SAT; batched witness recovery; moving window prisms; pair contact limit.
"""Height-field/convex contacts, one separating-axis query per prism inside a device loop.

Each pair moves the box or mesh hull into the height-field frame once; the moved hull stays
resident across the prism loop, and the SAT emitter blocks the edge products internally.
A pair is served in one of two modes, chosen by its static table row:

- Whole field (a field of at most four prisms, window None): the face and edge tables of every
  prism are baked as constants and the loop writes the pair's fixed interval in original prism order.
- Moving window (any larger field): the hull's tight bounding box in the height-field frame selects
  the subgrid of the field, as MuJoCo does. The six vertices of every window prism are computed on
  the device, and the loop builds each prism's face and edge tables from them before the query.
  Window slot 2 * (row * cols + col) + triangle holds prism triangle of window cell (row, col);
  prisms outside the subgrid, outside the box in x/y, or entirely below the hull are masked off.
  When the window has more than 50 slots, the deepest-then-farthest selection keeps at most 50
  contacts per pair.
- Cone carrier (a box that carries an analytic cone, on any field): the slots are only marked
  inactive here; narrowphase_cone writes them.
"""

from itertools import combinations
from math import sqrt

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.contact.convex_ccd.convex_sat import kernel as _convex_sat
from neuron_sim.contact.hfield import hfield_capsule_limit as _hfield_capsule_limit
from neuron_sim.contact.hfield import hfield_interval_store as _hfield_interval_store
from neuron_sim.contact.hfield import hfield_prism_features as _hfield_prism_features
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import kernel as convex
from neuron_sim.contact.convex_ccd.narrowphase_sphere_convex import kernel as lowering
from neuron_sim.contact.hfield.hfield_box_prism import _columns, _gather
from neuron_sim.contact.hfield.hfield_sphere_pair.kernel import _vertices
from neuron_sim.contact.hfield.narrowphase_hfield_sphere import kernel as terrain
from neuron_sim.contact.hfield.narrowphase_hfield_sphere.kernel import HFieldKernel
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _frame
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.mesh import _hull
from neuron_sim.contact.hfield.narrowphase_hfield_convex.static import BINDING, CONE, tables

_CAND = ('cand_dist', 'cand_pos', 'cand_frame')
_FACES = ((2, 1, 0), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5))
_LIMIT = frozenset(('prism_ids', 'prism_min', 'prism_max', 'prism_sum', 'prism_equal', 'prism_delta',
                    'prism_nearest'))
_MAXCONPAIR = 50


def _inverse(work, square):
    valid = work.op('greater', square, work.op('fill', square, 0.))
    return work.own(emit_recip_or(work.cx, square, valid, 0.))


def _transform(work, hull, rotation, center):
    """Multiply pose rows by the shared vertex and normal tables on Tensor."""
    cx = work.cx
    values = np.concatenate((hull.vert, hull.face_normal, hull.edge_face_normal.reshape(-1, 3)))
    products = work.temp(3, len(values))
    scratch = work.temp(1, 128)
    for start in range(0, len(values), 512):
        block = np.ascontiguousarray(values[start:start + 512].T, np.float32)
        weights = work.temp(1, block.shape[1])
        cx.ops.append(('selector', weights.ref(), block, None))
        cx.instructions['DMA'] += 1
        cx.ops.append(('rotate', products.cols(start, block.shape[1]).ref(), rotation.ref(),
                       (weights.slot, scratch.slot)))
        cx.instructions['Tensor'] += 6 * cx.G
        cx.instructions['Vector'] += 6 * cx.G
    vertices = work.op('add', products.cols(0, len(hull.vert)), center)
    normals = work.op('copy', products.cols(len(hull.vert), len(hull.face)))
    ends, cones = (work.temp(6, len(hull.edge)) for _ in range(2))
    for side in range(2):
        for index, vertex in enumerate(hull.edge[:, side]):
            cx.issue('copy', ends.rows(3 * side, 3).cols(index), vertices.cols(int(vertex)))
            cx.issue('copy', cones.rows(3 * side, 3).cols(index),
                     products.cols(len(hull.vert) + len(hull.face) + 2 * index + side))
    return vertices, normals, ends, cones


def _rotate(slots, dest, source, buffers):
    weights, scratch = buffers
    matrix = _conv._view(slots, source)
    target = _conv._view(slots, dest)
    for group in range(matrix.shape[1]):
        for row in range(3):
            trans = nl.ndarray((3, 128), nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=trans, data=matrix[:, group, 0, 3 * row:3 * row + 3])
            stationary = slots[scratch][:3, group, 0, :]
            nisa.tensor_copy(dst=stationary, src=trans, engine=nisa.vector_engine)
            result = nl.ndarray((128, target.shape[3]), nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=result, stationary=stationary, moving=slots[weights][:3, 0, 0, :], accumulate=False)
            nisa.tensor_copy(dst=target[:, group, row, :], src=result, engine=nisa.vector_engine)


def _triangles(work, delta, indices):
    op = work.op
    corners = [_gather(work, delta, ids) for ids in zip(*indices, strict=True)]
    first, second, third = corners
    normal = work.cross(op('sub', third, second), op('sub', second, first))
    inverse = _inverse(work, work.dot(normal, normal))
    projection = op('mul', normal, op('mul', work.dot(normal, second), inverse))
    relative = [op('sub', corner, projection) for corner in corners]
    weights = [op('mul', work.dot(work.cross(relative[index - 1], relative[index - 2]), normal), inverse)
               for index in range(3)]
    return projection, weights, inverse


def _rsqrt_seed(cx, value):
    return cx.binary('rsqrt_exact', value)


def _edge_point(work, edges, pair, prism_units):
    op = work.op
    segments = []
    for index, table in enumerate(edges):
        edge_id, ramp = op('copy', pair.cols(index)), work.ramp(table.shape[1])
        selected = work.point(table, edge_id, ramp)
        start = selected.rows(0, 3)
        delta = op('sub', selected.rows(3, 3), start)
        squared = work.dot(delta, delta)
        if index:
            baked = work.point(prism_units, edge_id, ramp)
            unit, length = baked.rows(0, 3), baked.rows(3, 1)
        else:
            safe = work.choose(op('le', squared, 0.), op('fill', squared, 1.), squared)
            inverse = work.own(emit_rsqrt(work.cx, safe, seed=_rsqrt_seed, steps=0))
            unit, length = op('mul', delta, inverse), op('mul', squared, inverse)
        half = op('scale', length, .5)
        middle = op('scale', op('add', start, selected.rows(3, 3)), .5)
        segments.append((unit, middle, half))
    first, second = segments
    translation = op('sub', first[1], second[1])
    cosine = work.dot(first[0], second[0])
    perpendicular = op('sub', first[0], op('mul', cosine, second[0]))
    numerator = op('neg', work.dot(perpendicular, translation))
    denominator = work.dot(perpendicular, first[0])
    amount = op('mul', numerator, _inverse(work, denominator))

    def at(segment, value):
        unit, middle, half = segment[:3]
        lower = op('neg', half)
        clipped = work.choose(op('greater', lower, value), lower, value)
        return op('add', middle, op('mul', unit, work.choose(op('greater', clipped, half), half, clipped)))

    near = at(first, amount)
    projected = work.dot(op('sub', near, second[1]), second[0])
    other = at(second, projected)
    clamped = op('greater', op('abs', projected), second[2])
    near = work.choose(clamped, at(first, work.dot(op('sub', other, first[1]), first[0])), near)
    return op('scale', op('add', near, other), .5)


def _query(work, left, right, center, prism_units):
    op = work.op
    geometry = tuple(tile for fields in zip(left, right, strict=True) for tile in fields)
    face, overlap, pair, distance, edge_axis, separated = map(work.own, _convex_sat.emit_sat_gaussmap(
        work.cx, center, None, None, *geometry))
    delta = op('sub', left[1], face)
    owner = op('ge', work.sum(op('le', work.dot(delta, delta), 0.)), 1.)
    extremes = []
    for vertices, direction in ((left[0], face), (right[0], op('neg', face))):
        index = work.index(work.dot(vertices, direction))
        extremes.append(work.point(vertices, index, work.ramp(vertices.shape[1])))
    shift = op('mul', face, op('scale', overlap, .5))
    single = work.choose(owner, op('add', extremes[1], shift), op('sub', extremes[0], shift))
    edge = op('greater', distance, op('neg', overlap))
    depth = work.choose(edge, distance, op('neg', overlap))
    axis = work.choose(edge, edge_axis, face)
    point = work.choose(edge, _edge_point(work, (left[2], right[2]), pair, prism_units), single)
    depth = work.choose(separated, op('fill', depth, 1.), depth)
    return convex._transpose(work, point), convex._transpose(work, axis), depth


def _scale(work, *tables):
    largest = []
    for vertices in tables:
        magnitude = work.op('abs', vertices)
        rows = [magnitude.rows(index, 1) for index in range(3)]
        values = _columns(work, *rows)
        largest.append(work.point(values, work.index(values), work.ramp(values.shape[1])))
    return largest[0] if len(largest) == 1 else work.choose(work.op('greater', *largest), *largest)


def _clip(cx, edges, origins, normals, total, count):
    work = _convex._Work(cx)
    edge = work.temp(6, 1)
    begin = len(cx.ops)
    before = cx.instructions.copy()
    clipped, mask = map(work.own, _convex.emit_clip_edge_to_planes(
        cx, edge.rows(0, 3), edge.rows(3, 3), origins, normals))
    midpoint = work.op('scale', work.sum(clipped), .5)
    cx.issue('add', total, total, work.choose(mask, midpoint, 0.))
    cx.issue('add', count, count, work.op('copy', mask))
    width = edges.shape[1]
    for engine, value in before.items():
        cx.instructions[engine] += (width - 1) * (cx.instructions[engine] - value)
    cx.instructions['Vector'] += width
    cx.ops[begin:] = [('clip_edges', edge.slot, edges.ref(), tuple(cx.ops[begin:]))]
    work.keep()


def _constrain(cx, left, right, hull, point, axis, depth):
    """Clip both edge sets after separating the hulls."""
    work = _convex._Work(cx)
    op = work.op
    shift = op('mul', convex._transpose(work, axis), depth)
    half = op('scale', shift, .5)
    moved = op('add', left[0], shift)
    shared = op('add', convex._transpose(work, point), half)
    tolerance = op('scale', _scale(work, moved, right[0]), 16 * 2.**-23)
    solid_origins = _gather(work, moved, hull.face[:, 0].tolist())
    prism_origins = _gather(work, right[0], tuple(face[0] for face in _FACES))
    outside = []
    for origins, normals in ((solid_origins, left[1]), (prism_origins, right[1])):
        distances = work.dot(op('sub', shared, origins), normals)
        outside.append(work.sum(op('greater', distances, tolerance)))
    invalid = op('ge', op('add', *outside), 1.)
    work.keep(shift, half, solid_origins, prism_origins, invalid)
    edges = work.temp(*left[2].shape)
    for start in (0, 3):
        cx.issue('copy', edges.rows(start, 3), op('add', left[2].rows(start, 3), shift))
    total, count = op('fill', shift, 0.), op('fill', depth, 0.)
    _clip(cx, edges, prism_origins, right[1], total, count)
    _clip(cx, right[2], solid_origins, left[1], total, count)
    center = op('sub', op('mul', total, _inverse(work, count)), half)
    result = work.choose(op('mul', invalid, op('ge', count, 1.)), convex._transpose(work, center), point)
    work.keep(result)
    return result


def _witness(cx, center, solid, prism, axis, depth, point):
    """Recover a shared support triangle instead of an arbitrary tied vertex."""
    work = _convex._Work(cx)
    op = work.op
    reverse = _gather(work, solid, reversed(range(solid.shape[1])))
    ramp = work.ramp(solid.shape[1])
    triangle = work.ramp(3)
    deltas, midpoints = [], []

    def support(direction, retain=()):
        half = work.choose(op('ge', direction.rows(2, 1), 0.), prism.cols(3, 3), prism.cols(0, 3))
        first = work.point(half, work.index(work.dot(half, direction)), triangle)
        second = work.point(reverse, work.index(op('neg', work.dot(reverse, direction))), ramp)
        deltas.append(op('sub', first, second))
        midpoints.append(op('scale', op('add', first, second), .5))
        work.keep(reverse, ramp, triangle, *deltas, *midpoints, *retain)

    support(op('sub', center, op('scale', work.sum(prism), 1. / 6)))
    support(op('neg', deltas[0]))
    edge = op('sub', deltas[1], deltas[0])
    fraction = op('mul', work.dot(deltas[1], edge), _inverse(work, work.dot(edge, edge)))
    fraction = work.extra('clamp01', work.temp(1, 1), fraction)
    support(op('sub', op('mul', edge, fraction), deltas[1]))
    projection, weights, _ = _triangles(work, _columns(work, *deltas), [(0, 1, 2)])
    starts = _columns(work, *deltas)
    ends = _gather(work, starts, (1, 2, 0))
    edges = op('sub', ends, starts)
    amount = op('mul', work.dot(ends, edges), _inverse(work, work.dot(edges, edges)))
    amount = work.extra('clamp01', work.temp(1, 3), amount)
    closest = op('sub', ends, op('mul', edges, amount))
    nearest = work.point(closest, work.index(op('neg', work.dot(closest, closest))), triangle)
    inside = op('ge', work.sum(op('greater', _columns(work, *weights), op('fill', amount, 0.))), 3.)
    normal = work.cross(op('sub', deltas[1], deltas[0]), op('sub', deltas[2], deltas[0]))
    radius = op('scale', _scale(work, starts), 4 * 2.**-23)
    boundary = op('mul', inside, op('le', op('sub', work.dot(projection, projection), op('mul', radius, radius)), 0.))
    direction = op('neg', work.choose(inside, projection, nearest))
    support(work.choose(boundary, normal, direction), (boundary, normal))
    faces = ((0, 1, 2), (0, 3, 1), (0, 2, 3), (3, 2, 1))
    for added in range(4, 7):
        projections, _, inverse = _triangles(work, _columns(work, *deltas), faces)
        squared = work.dot(projections, projections)
        valid = op('mul', op('greater', inverse, op('fill', inverse, 0.)), op('ge', squared, 1e-30))
        outside = valid
        length = op('mul', squared, work.own(emit_rsqrt(cx, work.choose(valid, squared, 1.))))
        tolerance = op('scale', length, 1e-7)
        for vertex in deltas:
            beyond = op('sub', work.dot(vertex, projections), squared)
            valid = op('mul', valid, op('le', op('sub', beyond, tolerance), 0.))
            outside = op('mul', outside, op('ge', op('add', beyond, tolerance), 0.))
        scores = work.choose(outside, squared, work.choose(valid, op('neg', squared), -3.4e38))
        directions = work.choose(outside, op('neg', projections), projections)
        direction = work.point(directions, work.index(scores), work.ramp(len(faces)))
        if added == 4:
            direction = work.choose(boundary, op('neg', normal), direction)
        support(direction)
        faces += tuple((added, *edge) for edge in combinations(range(added), 2))
    delta, middle = _columns(work, *deltas), _columns(work, *midpoints)
    work.keep(delta, middle)
    projections, weights, inverse = _triangles(work, delta, faces)
    target = op('mul', convex._transpose(work, axis), depth)
    error = op('sub', projections, target)
    valid = op('mul', op('le', work.dot(error, error), 1e-12), op('greater', inverse, op('fill', inverse, 0.)))
    terms = []
    for weight, ids in zip(weights, zip(*faces, strict=True), strict=True):
        valid = op('mul', valid, op('ge', weight, 0.))
        terms.append(op('mul', weight, _gather(work, middle, ids)))
    recovered = work.point(op('add', terms[0], op('add', terms[1], terms[2])), work.index(valid), work.ramp(len(faces)))
    direction = convex._transpose(work, axis)
    counts = []
    tolerance = op('scale', _scale(work, solid, prism), 8 * 2.**-23)
    for vertices, sign in ((solid, 1.), (prism, -1.)):
        score = op('scale', work.dot(vertices, direction), sign)
        best = work.point(score, work.index(score), work.ramp(vertices.shape[1]))
        counts.append(work.sum(op('le', op('sub', op('sub', best, score), tolerance), 0.)))
    tied = op('mul', op('ge', counts[0], 2.), op('ge', counts[1], 2.))
    tied = op('mul', tied, op('ge', op('add', *counts), 5.))
    result = work.choose(op('mul', tied, op('ge', work.sum(valid), 1.)), convex._transpose(work, recovered), point)
    work.keep(result)
    return result


def _prisms(work, field, count):
    pieces = [_hull(vertices, _FACES) for vertices in _vertices(field, np.arange(count))]
    units = []
    for piece in pieces:
        edges = []
        for start, end in piece.edge:
            delta = piece.vert[end] - piece.vert[start]
            length = np.float32(sqrt(sum(value * value for value in delta)))
            edges.append((*(delta / length), length))
        units.append(np.asarray(edges, np.float32).T)
    sources, targets = [], []
    for values in ([piece.vert.T for piece in pieces], [piece.face_normal.T for piece in pieces],
                   [piece.vert[piece.edge].reshape(-1, 6).T for piece in pieces],
                   [piece.edge_face_normal.reshape(-1, 6).T for piece in pieces], units):
        packed = np.stack(values).reshape(count, -1)
        source = work.temp(*packed.shape)
        work.cx.ops.append(('hull_constant', source.ref(), packed, None))
        work.cx.instructions['DMA'] += 1
        sources.append(source.slot)
        targets.append(work.temp(*values[0].shape))
    return tuple(sources), tuple(targets)


def _pair(cx, interval, row):
    start, width = interval
    hill, solid, field, hull, _ = row
    rows, cols = field.hfield_data.shape
    count = 2 * (rows - 1) * (cols - 1)
    work = _convex._Work(cx)
    xpos, xmat = cx.fields['geom_xpos'], cx.fields['geom_xmat']
    origin, matrix = xpos.rows(int(hill), 1), xmat.rows(int(hill), 1)
    delta = work.op('sub', xpos.rows(int(solid), 1), origin)
    inverse = work.own(_math.emit_mat_t(cx, matrix))
    rotation = work.own(_math.emit_mat_mat(cx, inverse, xmat.rows(int(solid), 1)))
    center = convex._transpose(work, work.own(_math.emit_mat_vec(cx, inverse, delta)))
    left = _transform(work, hull, rotation, center)
    work.keep(center, *left)
    sources, right = _prisms(work, field, count)
    candidates = tuple(cx.fields[name] for name in _CAND)
    for table, fill in zip(candidates, (CONTACT_INACTIVE_DIST, 0., 0.), strict=True):
        if count < width:
            tail = table.rows(start + count, width - count)
            cx.issue('fill', tail, tail, fill)
    begin = len(cx.ops)
    before = cx.instructions.copy()
    scratch = _convex._Work(cx)
    point, axis, depth = _query(scratch, left, right[:4], center, right[4])
    scratch.keep(point, axis, depth)
    point = scratch.own(_constrain(cx, left, right, hull, point, axis, depth))
    point = scratch.own(_witness(cx, center, left[0], right[0], axis, depth, point))
    position = scratch.op('add', origin, scratch.own(_math.emit_mat_vec(cx, matrix, point)))
    normal = scratch.op('neg', scratch.own(_math.emit_mat_vec(cx, matrix, axis)))
    frame = scratch.own(_frame(cx, normal))
    records = tuple(scratch.temp(1, size) for size in (1, 3, 9))
    _hfield_interval_store.emit(cx, *records, (0, 1), scratch.op('lt', depth, 0.), depth, position, frame)
    body = tuple(cx.ops[begin:])
    del cx.ops[begin:]
    for engine, value in before.items():
        cx.instructions[engine] += (count - 1) * (cx.instructions[engine] - value)
    cx.instructions['Vector'] += count * (len(right) + len(records))
    loads = tuple(zip(sources, (tile.slot for tile in right), strict=True))
    stores = tuple((tile.slot, table.ref()) for tile, table in zip(records, candidates, strict=True))
    cx.ops.append(('prisms', (start, count), (loads, stores), body))
    scratch.keep()
    work.keep()


def _window_prisms(cx, field, window, vertices, packed, masks):
    """Write the window prisms under the hull's bounding box into packed vertex rows and masks.

    vertices is the borrowed (3, n) hull in the height-field frame. Row k of packed holds the six
    corners of window slot k in column axis * 6 + corner (bottom corners 0-2, top corners 3-5); row k
    of masks is 1 when that prism can touch the hull. The bounding box is the tight one of the hull
    vertices, without margin, as the static tables admit only zero margin and gap.
    """
    work = _convex._Work(cx)
    op = work.op
    lowest, highest = work.temp(3, 1), work.temp(3, 1)
    cx.issue('min_cols', lowest, vertices)
    cx.issue('min_cols', highest, op('neg', vertices))
    lower = convex._transpose(work, lowest)
    upper = convex._transpose(work, op('neg', highest))
    size = tuple(map(float, field.hfield_size))
    active = None
    for axis in range(3):
        inside = op('mul', op('le', lower.cols(axis), size[axis]),
                    op('ge', upper.cols(axis), -size[3 if axis == 2 else axis]))
        active = inside if active is None else op('mul', active, inside)
    grid = terrain.emit_subgrid(work, field, terrain._height_blocks(work, field), lower, upper, window)
    prisms = terrain.emit_prisms(work, grid, window, size[3], lower.cols(2), active, release=True)
    for index, (points, valid) in enumerate(prisms):
        step = _convex._Work(cx)
        for dim in range(2):
            valid = step.op('mul', valid, step.op('greater', upper.cols(dim), points[1 if dim else 0][dim]))
            valid = step.op('mul', valid, step.op('greater', points[2][dim], lower.cols(dim)))
        cx.issue('copy', masks.rows(index, 1), valid)
        for corner, point in enumerate(points):
            for axis, value in enumerate(point):
                cx.issue('copy', packed.rows(index, 1).cols(axis * 6 + corner), value)
        step.keep()
    work.keep()


def _window_pair(cx, model, pair, interval, row):
    """Write one pair's window slots: one SAT query per window prism, then the pair contact limit.

    The loop body is the whole-field body; only its prism tables come from the per-slot vertices
    instead of baked constants. Local records keep one row per window slot until the limit and the
    interval store, so the candidate interval is written once, in window slot order.
    """
    start, width = interval
    hill, solid, field, hull, window = row
    count = 2 * int(window[0]) * int(window[1])
    if count != width:
        raise ValueError(f'hfield_convex pair {pair}: window {window[0]}x{window[1]} needs {count} slots, '
                         f'layout provides {width}')
    work = _convex._Work(cx)
    op = work.op
    xpos, xmat = cx.fields['geom_xpos'], cx.fields['geom_xmat']
    origin, matrix = xpos.rows(int(hill), 1), xmat.rows(int(hill), 1)
    delta = op('sub', xpos.rows(int(solid), 1), origin)
    inverse = work.own(_math.emit_mat_t(cx, matrix))
    rotation = work.own(_math.emit_mat_mat(cx, inverse, xmat.rows(int(solid), 1)))
    center = convex._transpose(work, work.own(_math.emit_mat_vec(cx, inverse, delta)))
    left = _transform(work, hull, rotation, center)
    work.keep(center, *left)
    packed, masks = work.temp(count, 18), work.temp(count, 1)
    _window_prisms(cx, field, window, left[0], packed, masks)
    current = work.temp(3, 6)
    local = tuple(work.temp(count, size) for size in (1, 3, 9))
    for tile, fill in zip(local, (CONTACT_INACTIVE_DIST, 0., 0.), strict=True):
        cx.issue('fill', tile, tile, fill)
    begin = len(cx.ops)
    before = cx.instructions.copy()
    prism = _convex._Work(cx)
    normals, edges, edge_normals, units = _hfield_prism_features.emit(prism, current)
    right = (current, normals, edges, edge_normals)
    scratch = _convex._Work(cx)
    point, axis, depth = _query(scratch, left, right, center, units)
    scratch.keep(point, axis, depth)
    point = scratch.own(_constrain(cx, left, right, hull, point, axis, depth))
    point = scratch.own(_witness(cx, center, left[0], right[0], axis, depth, point))
    position = scratch.op('add', origin, scratch.own(_math.emit_mat_vec(cx, matrix, point)))
    normal = scratch.op('neg', scratch.own(_math.emit_mat_vec(cx, matrix, axis)))
    frame = scratch.own(_frame(cx, normal))
    records = tuple(scratch.temp(1, size) for size in (1, 3, 9))
    _hfield_interval_store.emit(cx, *records, (0, 1), scratch.op('lt', depth, 0.), depth, position, frame)
    body = tuple(cx.ops[begin:])
    del cx.ops[begin:]
    for engine, value in before.items():
        cx.instructions[engine] += (count - 1) * (cx.instructions[engine] - value)
    cx.instructions['Vector'] += count * (1 + len(records))
    stores = tuple((record.slot, tile.ref()) for record, tile in zip(records, local, strict=True))
    cx.ops.append(('prisms', (0, count), (((packed.slot, current.slot),), stores), body))
    scratch.keep()
    prism.keep()
    dists, points, frames = local
    hits = op('mul', op('lt', dists, 0.), masks)
    keep = hits
    if count > _MAXCONPAIR:
        geoms = work.temp(count, 2, nl.int32)
        for col, number in enumerate((hill, solid)):
            cx.issue('fill', geoms.cols(col), geoms.cols(col), int(number))
        keep, source, *_ = _hfield_capsule_limit.emit(cx, hits, geoms, dists, points, frames)
        work.own(keep)
        cx.release(source)
    candidates = tuple(cx.fields[name] for name in _CAND)
    _hfield_interval_store.emit(cx, *candidates, interval, keep, dists, points, frames)
    work.keep()


def _inactive(cx, interval):
    """Mark a cone-carrier pair's slots inactive; narrowphase_cone writes them afterwards."""
    start, width = interval
    for name, fill in zip(_CAND, (CONTACT_INACTIVE_DIST, 0., 0.), strict=True):
        rows = cx.fields[name].rows(start, width)
        cx.issue('fill', rows, rows, fill)


def emit(cx, model, constants=None):
    """Update only reserved candidate rows, borrowing all caller fields.

    A row whose window is None uses the whole-field prisms, a cone-carrier row only marks its slots
    inactive, and any other row uses its moving window.
    """
    table = tables(model)
    if table is not None:
        family, intervals, rows = table
        for pair, (interval, row) in enumerate(zip(intervals, rows, strict=True), family.pairs.start):
            if row[4] == CONE:
                _inactive(cx, interval)
            elif row[4] is None:
                _pair(cx, interval, row)
            else:
                _window_capacity(cx, model, pair, interval, row)


def _window_capacity(cx, model, pair, interval, row):
    """Emit one window pair; name the pair and its window when the window does not fit in SBUF.

    The window keeps about 40 values per slot live (packed prism corners, masks, local records and the
    pair limit), so the largest window that fits shrinks as the environment group G grows.
    """
    try:
        _window_pair(cx, model, pair, interval, row)
    except _conv.CapacityError as error:
        raise _window_error(pair, interval, row, cx.G, error) from error


def _window_error(pair, interval, row, G, error):
    """The CapacityError that names a window pair, its two geoms and its window."""
    rows, cols = row[4]
    return _conv.CapacityError(
        f'hfield_convex pair {pair} (geoms {int(row[0])}, {int(row[1])}): window {rows}x{cols} = '
        f'{interval[1]} prism slots does not fit in SBUF at G={G} ({error}); use a coarser height '
        'field or a smaller box or mesh, or run on the cpu device')


def _largest_window(table):
    """(pair, interval, row) of the widest moving-window pair in a static table, or None without one."""
    if table is None:
        return None
    family, intervals, rows = table
    windows = [(interval[1], pair, interval, row)
               for pair, (interval, row) in enumerate(zip(intervals, rows, strict=True), family.pairs.start)
               if row[4] is not None and row[4] != CONE]
    return max(windows, key=lambda entry: entry[0])[1:] if windows else None


def _clip_loop(slots, dest, source, body):
    edges = _conv._view(slots, source)

    def visit(index):
        nisa.tensor_copy(dst=slots[dest], src=edges[:, :, :, nl.ds(index, 1)], engine=nisa.vector_engine)
        _convex.execute_ops(slots, body)

    nl.fori_loop(0, edges.shape[3], visit, unroll=False)


def _loop(slots, bounds, moves, body):
    start, count = bounds
    loads, stores = moves

    def visit(index):
        for source, dest in loads:
            value = slots[source][:, :, nl.ds(index, 1), :]
            nisa.tensor_copy(dst=slots[dest], src=value.reshape(slots[dest].shape), engine=nisa.vector_engine)
        for instruction in body:
            if instruction[0] == 'clip_edges':
                _clip_loop(slots, *instruction[1:])
            else:
                _convex.execute_ops(slots, (instruction,))
        for source, dest in stores:
            target = _conv._view(slots, dest)[:, :, nl.ds(start + index, 1), :]
            nisa.tensor_copy(dst=target, src=slots[source], engine=nisa.vector_engine)

    nl.fori_loop(0, count, visit, unroll=False)


def execute_ops(slots, ops):
    for instruction in ops:
        if instruction[0] == 'prisms':
            _loop(slots, *instruction[1:])
        elif instruction[0] == 'rotate':
            _rotate(slots, *instruction[1:])
        elif instruction[0] == 'height_row':
            terrain.execute_ops(slots, (instruction,))
        elif instruction[0] in _LIMIT:
            _hfield_capsule_limit.execute_ops(slots, (instruction,), lowering.execute_ops)
        else:
            lowering.execute_ops(slots, (instruction,))


def _build(model, group):
    cx = _conv.Context(group)
    layout = make_contact_layout(model)
    dims = {'contact_' + key: (layout.ncon_max, width) for key, width in compact._WIDTH.items()}
    dims.update(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9), cand_dist=(layout.ncand, 1),
                cand_pos=(layout.ncand, 3), cand_frame=(layout.ncand, 9), pair_hit=(layout.npair, 1),
                ncon=(1, 1), flags=(1, 1), overflow_count=(1, max(1, flags.counter_count())))
    table = tables(model)
    writes = tuple(name for name in BINDING.writes if all(dims[name]))
    reads = BINDING.reads if table is not None else writes
    try:
        for name in dict.fromkeys((*reads, *writes)):
            cx.fields[name] = cx.temp(*dims[name], nl.int32 if name in compact._INT else nl.float32)
    except _conv.CapacityError as error:
        # The candidate and contact tables grow with every window slot, so a large window can fill SBUF
        # here, before its own scratch is allocated: name the widest window, as _window_capacity does.
        widest = _largest_window(table)
        if widest is None:
            raise
        raise _window_error(*widest, group, error) from error
    if table is not None:
        emit(cx, model)
        pairs = table[0].pairs
        eligible = cx.fields['pair_hit'].rows(pairs.start, pairs.stop - pairs.start)
        cx.issue('fill', eligible, eligible, 1)
        compact.emit_compact(cx, layout, make_contact_params(model))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), lowering._broadcast_copies(cx)
    count = len(reads)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(first, second, third, fourth=None, fifth=None, sixth=None, seventh=None, eighth=None, ninth=None,
               tenth=None, eleventh=None, twelfth=None, thirteenth=None, fourteenth=None, fifteenth=None,
               sixteenth=None, seventeenth=None):
        args = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh, twelfth,
                thirteenth, fourteenth, fifteenth, sixteenth, seventeenth)
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            output = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    return HFieldKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                        shapes[:count], tuple(np.int32 if key in compact._INT else np.float32 for key in reads),
                        input_names=reads, output_names=writes, sbuf_slot_bytes=cx.slot_bytes)


def build(m, G=1):
    try:
        return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))
    except _conv.CapacityError as error:
        raise _conv.CapacityError(f'{BINDING.segment}: ngeom={m.ngeom}, G={G}: {error}') from error


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
