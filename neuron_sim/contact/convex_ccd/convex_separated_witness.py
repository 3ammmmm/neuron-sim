# Copyright 2024 DeepMind Technologies Limited
# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched support pairs; uncached vertex search.
"""Closest world-space pair on two strictly separated convex hulls.

At least one closest pair is vertex/face, face/vertex, or edge/edge
(including their boundaries). Without topology, all triples and chords
are admissible: the extra features lie in the hull and cannot improve
on its true minimum. Only static vertex indices are generated on host.
"""

from itertools import batched, combinations, product

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.convex_ccd.convex.kernel import _Work
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="convex_separated_witness",
    summary="Closest world-space pair on two strictly separated convex hulls.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('convex_separated_witness', ('vert_a', 'pos_a', 'mat_a', 'vert_b', 'pos_b', 'mat_b'),
                  ('point_a', 'point_b'))


def _transform(cx, vertices, matrix, offset=None):
    result = cx.temp(*vertices.shape)
    for index in range(vertices.shape[0]):
        row = _math.emit_mat_vec(cx, matrix, vertices.rows(index, 1))
        if offset is not None:
            cx.issue('add', row, row, offset)
        cx.issue('copy', result.rows(index, 1), row)
        cx.release(row)
    return result


def _better(cx, left, right):
    """Select a complete (squared distance, A.xyz, B.xyz) record per row."""
    result = cx.binary('copy', left)
    take = cx.binary('greater', left.cols(0), right.cols(0))
    for col in range(7):
        cx.issue('copy_if', result.cols(col), right.cols(col), take)
    cx.release(take)
    return result


def _winner(cx, records):
    count = records.shape[0]
    if count == 1:
        return cx.binary('copy', records)
    half = 1 << ((count - 1).bit_length() - 1)
    tail = count - half
    best = _better(cx, records.rows(0, tail), records.rows(half, tail))
    cx.issue('copy', records.rows(0, tail), best)
    cx.release(best)
    return _winner(cx, records.rows(0, half))


def _features(cx, first, second, pairs, kind, swap):
    work = _Work(cx)

    def gather(table, side, slot):
        return work.own(_conv.gather_static(cx, table, tuple(pair[side][slot] for pair in pairs)))

    def dot(left, right):
        return work.own(_math.emit_dot3(cx, left, right))

    def cross(left, right):
        return work.own(_math.emit_cross(cx, left, right))

    def step(base, weight, edge):
        return work.own(_math.emit_scale_add(cx, base, weight, edge))

    anchor = gather(first, 0, 0)
    point = gather(second, 1, 0)
    offset = work.op('sub', point, anchor)
    edge = work.op('sub', gather(first, 0, 1), anchor)
    if kind == 'line':
        square = dot(edge, edge)
        reciprocal = work.own(emit_recip_or(cx, square, work.op('ge', square, 2.**-126), 0.))
        weight = work.op('mul', dot(offset, edge), reciprocal)
        weight = work.choose(work.op('ge', weight, 0.), weight, 0.)
        weight = work.choose(work.op('le', weight, 1.), weight, 1.)
        left, right = step(anchor, weight, edge), point
        valid = None
    else:
        face = kind == 'face'
        other = (work.op('sub', gather(first, 0, 2), anchor) if face else
                 work.op('sub', point, gather(second, 1, 1)))
        normal = cross(edge, other)
        square = dot(normal, normal)
        valid = work.op('ge', square, 2.**-126)
        inverse = work.own(emit_recip_or(cx, square, valid, 0.))
        along = work.op('mul', dot(cross(offset, other), normal), inverse)
        across = work.op('mul', dot(cross(edge, offset), normal), inverse)
        valid = work.op('mul', valid, work.op('ge', along, 0.))
        valid = work.op('mul', valid, work.op('ge', across, 0.))
        if face:
            valid = work.op('mul', valid, work.op('le', work.op('add', along, across), 1.))
            left, right = step(step(anchor, along, edge), across, other), point
        else:
            valid = work.op('mul', valid, work.op('le', along, 1.))
            valid = work.op('mul', valid, work.op('le', across, 1.))
            left, right = step(anchor, along, edge), step(point, work.op('neg', across), other)
    gap = work.op('sub', left, right)
    score = dot(gap, gap)
    if valid is not None:
        score = work.choose(valid, score, float('inf'))
    records = cx.temp(len(pairs), 7)
    for col, tile in ((0, score), (1, right if swap else left), (4, left if swap else right)):
        cx.issue('copy', records.cols(col, tile.shape[1]), tile)
    work.keep()
    best = _winner(cx, records)
    cx.release(records)
    return best


def emit(cx, vert_a, pos_a, mat_a, vert_b, pos_b, mat_b):
    """Borrow six caller tiles, return two owned [128,G,1,3] SBUF tiles."""
    for vert, pos, mat in ((vert_a, pos_a, mat_a), (vert_b, pos_b, mat_b)):
        if vert.shape[1] != 3 or not vert.shape[0] or pos.shape != (1, 3) or mat.shape != (1, 9):
            raise ValueError('expected nonempty xyz vertices, one position and one row-major rotation')
    offset = cx.binary('sub', pos_b, pos_a)
    first, second = _transform(cx, vert_a, mat_a), _transform(cx, vert_b, mat_b, offset)
    cx.release(offset)
    best = None
    for swap, left, right in ((False, first, second), (True, second, first)):
        for kind, size, other_size in (('line', 2, 1), ('face', 3, 1), ('edges', 2, 2)):
            if swap and kind == 'edges':
                continue
            features = combinations(range(left.shape[0]), size)
            if kind == 'line' and left.shape[0] == 1:
                features = ((0, 0),)
            pairs = product(features, combinations(range(right.shape[0]), other_size))
            for block in batched(pairs, max(1, min(128, 384 // cx.G))):
                candidate = _features(cx, left, right, block, kind, swap)
                if best is None:
                    best = candidate
                else:
                    winner = _better(cx, best, candidate)
                    cx.release(best)
                    cx.release(candidate)
                    best = winner
    cx.release(first)
    cx.release(second)
    result = tuple(cx.binary('add', best.cols(col, 3), pos_a) for col in (1, 4))
    cx.release(best)
    return result


def build(m=None, G=1, *, vertices_a, vertices_b):
    """Standalone tensor ports; the fused path only needs emit."""
    cx = _conv.Context(G)
    inputs = [cx.temp(rows, width) for rows, width in
              ((vertices_a, 3), (1, 3), (1, 9), (vertices_b, 3), (1, 3), (1, 9))]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(vert_a, pos_a, mat_a, vert_b, pos_b, mat_b):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((vert_a, pos_a, mat_a, vert_b, pos_b, mat_b)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    cx.instructions['DMA'] += len(inputs) + len(outputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.peak, kernel, shapes[:len(inputs)])
