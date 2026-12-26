# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched hull pairs; batched GJK and clipping; batched support; resident single-point branch.
"""One penetrating, non-manifold hull pair. No separation or global compaction."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.contact.convex_ccd.convex_sat import kernel as _convex_sat
from neuron_sim.contact.convex_ccd import convex_separated_slots as _convex_separated_slots
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _frame
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex.static import tables
from neuron_sim.types import Binding
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="convex_single_pair",
    summary="One penetrating, non-manifold hull pair without separation or global compaction.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_convex_single_pair', ('geom_xpos', 'geom_xmat'), ('cand_dist', 'cand_pos', 'cand_frame'))


def _world(cx, hull, matrix, offset):
    work = _convex._Work(cx)

    def rotate(local):
        source = work.temp(3, len(local))
        for col, vertex in enumerate(local):
            for dim, value in enumerate(vertex):
                cell = source.rows(dim, 1).cols(col)
                cx.issue('fill', cell, cell, float(value))
        dest = work.temp(3, len(local))
        for row in range(3):
            terms = [work.op('mul', source.rows(dim, 1), matrix.cols(3 * row + dim)) for dim in range(3)]
            cx.issue('add', dest.rows(row, 1), work.op('add', *terms[:2]), terms[2])
        return dest

    vertices = rotate(hull.vert)
    if offset is not None:
        vertices = work.op('add', vertices, offset)
    normals = rotate(hull.face_normal)
    work.keep(vertices, normals)
    ends, cones = (work.temp(6, len(hull.edge)) for _ in range(2))
    for side in range(2):
        for col, index in enumerate(hull.edge[:, side]):
            cx.issue('copy', ends.rows(3 * side, 3).cols(col), vertices.cols(int(index)))
        cx.issue('copy', cones.rows(3 * side, 3), rotate(hull.edge_face_normal[:, side]))
        work.keep(vertices, normals, ends, cones)
    return vertices, normals, ends, cones


def _edge_midpoint(work, ends_a, ends_b, pair):
    def segment(table, index):
        selected = work.point(table, work.op('copy', index), work.ramp(table.shape[1]))
        start = selected.rows(0, 3)
        return start, work.op('sub', selected.rows(3, 3), start)

    def inverse(square):
        return work.own(emit_recip_or(work.cx, square, work.op('greater', square, zero), 0.))

    def clamp(value):
        return work.extra('clamp01', work.temp(1, 1), value)

    start_a, dir_a = segment(ends_a, pair.cols(0))
    start_b, dir_b = segment(ends_b, pair.cols(1))
    between = work.op('sub', start_b, start_a)
    normal = work.cross(dir_a, dir_b)
    zero = work.op('fill', pair.cols(0), 0.)
    along = work.dot(work.cross(between, dir_b), normal)
    param = clamp(work.op('mul', along, inverse(work.dot(normal, normal))))
    point_a = work.op('add', start_a, work.op('mul', param, dir_a))

    def project(point, start, direction):
        along = work.dot(work.op('sub', point, start), direction)
        fraction = clamp(work.op('mul', along, inverse(work.dot(direction, direction))))
        return work.op('add', start, work.op('mul', direction, fraction))

    point_b = project(point_a, start_b, dir_b)
    return work.op('scale', work.op('add', project(point_b, start_a, dir_a), point_b), .5)


def emit(cx, xpos, xmat, first, second, hull_a, hull_b, margin=0.):
    """Borrow pose tiles [P,G,ngeom,3/9]; return four whole pair-local slot tiles."""
    work = _convex._Work(cx)
    center = work.temp(3, 1)
    origin = xpos.rows(second, 1)
    delta = work.op('sub', xpos.rows(first, 1), origin)
    for dim in range(3):
        cx.issue('copy', center.rows(dim, 1), delta.cols(dim))
    left = _world(cx, hull_a, xmat.rows(first, 1), center)
    right = _world(cx, hull_b, xmat.rows(second, 1), None)
    geometry = tuple(tile for fields in zip(left, right, strict=True) for tile in fields)
    face, overlap, pair, edge_dist, edge_axis, separated = _convex_sat.emit_sat_gaussmap(cx, center, None, None,
                                                                                         *geometry)
    for tile in (*geometry, face, overlap, pair, edge_dist, edge_axis, separated):
        work.own(tile)
    face_dist = work.op('neg', overlap)
    edge = work.op('greater', edge_dist, face_dist)
    depth = work.choose(edge, edge_dist, face_dist)
    axis = work.choose(edge, edge_axis, face)
    diff = work.op('sub', left[1], face)
    owner = work.op('ge', work.sum(work.op('le', work.dot(diff, diff), 0.)), 1.)

    def support(vertices, direction):
        return work.point(vertices, work.index(work.dot(vertices, direction)), work.ramp(vertices.shape[1]))

    vertex = work.choose(owner, support(right[0], work.op('neg', face)), support(left[0], face))
    shift = work.op('mul', face, work.op('scale', face_dist, .5))
    point = work.op('add', vertex, work.choose(owner, work.op('neg', shift), shift))
    point = work.choose(edge, _edge_midpoint(work, left[2], right[2], pair), point)
    pos, normal = work.temp(1, 3), work.temp(1, 3)
    for dim in range(3):
        cx.issue('add', pos.cols(dim), origin.cols(dim), point.rows(dim, 1))
        cx.issue('copy', normal.cols(dim), axis.rows(dim, 1))
    work.keep(depth, pos, normal)
    frame = work.own(_frame(cx, normal))
    records = _convex_separated_slots.emit(cx, depth, pos, frame, margin)
    valid = work.temp(4, 1, nl.int32)
    cx.issue('lt', valid, records[0], float(margin))
    work.keep(valid)
    return *records, valid


def build(model, G=1):
    """Standalone replay for a model with just this one four-slot pair."""
    (group,) = tables(model.cast(np.float32))
    first, second, indices, left, right, _, _, margins = group
    if indices.shape != (1, 4) or make_contact_layout(model).ncand != 4:
        raise ValueError('standalone replay requires one four-slot hull pair')
    cx = _conv.Context(G)
    inputs = [cx.temp(model.ngeom, width) for width in (3, 9)]
    outputs = emit(cx, *inputs, int(first[0]), int(second[0]), left, right, float(margins[0]))
    indices = tuple(tile.slot for tile in outputs)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(xpos, xmat):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=xpos)
        nisa.dma_copy(dst=slots[1], src=xmat)
        _convex.execute_ops(slots, ops)
        result = []
        for index in indices:
            output = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    cx.instructions['DMA'] += 6
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:2], output_names=(*BINDING.writes, 'valid'))
