# Copyright 2024 DeepMind Technologies Limited
# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched support pairs; uncached vertex search.
"""World-space support pair for two nonempty, independently posed convex hulls."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math

OPERATOR = Operator(
    name="separated_support_pair",
    summary="World-space support pair for two nonempty, independently posed convex hulls.",
    reference=(),
    kernel=("build", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def _support(cx, vert, pos, mat, direction, *, maximum):
    count, width = vert.shape
    if count < 1 or width != 3 or pos.shape != (1, 3) or mat.shape != (1, 9) or direction.shape != (1, 3):
        raise ValueError('expected V nonempty xyz rows, a position, a row-major matrix and a direction')
    local = _math.emit_mat_t_vec(cx, mat, direction)
    products = cx.temp(count, 3)
    cx.issue('mul_rows', products, vert, local)
    cx.release(local)
    scores = cx.temp(count, 1)
    cx.issue('sum_cols', scores, products)
    cx.release(products)
    best = cx.binary('copy', scores.rows(0, 1))
    vertex = cx.binary('copy', vert.rows(0, 1))
    index = cx.temp(1, 1, nl.int32)
    cx.issue('fill', index, index, 0)
    for row in range(1, count):
        score = scores.rows(row, 1)
        wins = cx.binary('greater', score, best) if maximum else cx.binary('greater', best, score)
        candidate = cx.temp(1, 1, nl.int32)
        cx.issue('fill', candidate, candidate, row)
        cx.issue('copy_if', index, candidate, wins)
        cx.issue('copy_if', best, score, wins)
        for col in range(3):
            cx.issue('copy_if', vertex.cols(col), vert.rows(row, 1).cols(col), wins)
        cx.release(candidate)
        cx.release(wins)
    cx.release(scores)
    cx.release(best)
    point = _math.emit_mat_vec(cx, mat, vertex)
    cx.release(vertex)
    cx.issue('add', point, point, pos)
    return point, index


def emit(cx, vert_a, pos_a, mat_a, vert_b, pos_b, mat_b, direction):
    """Borrow seven SBUF tiles; return owned (point_a, point_b, index_a, index_b)."""
    point_a, index_a = _support(cx, vert_a, pos_a, mat_a, direction, maximum=True)
    point_b, index_b = _support(cx, vert_b, pos_b, mat_b, direction, maximum=False)
    return point_a, point_b, index_a, index_b


def build(G=1, *, vertices_a, vertices_b):
    """Standalone tensor ports; no Data fields or collision slots are modified."""
    cx = _conv.Context(G)
    inputs = [cx.temp(rows, width) for rows, width in
              ((vertices_a, 3), (1, 3), (1, 9), (vertices_b, 3), (1, 3), (1, 9), (1, 3))]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(vert_a, pos_a, mat_a, vert_b, pos_b, mat_b, direction):
        slots = [nl.ndarray(shape, dtypes[slot], buffer=nl.sbuf) for slot, shape in enumerate(shapes)]
        for slot, source in enumerate((vert_a, pos_a, mat_a, vert_b, pos_b, mat_b, direction)):
            nisa.dma_copy(dst=slots[slot], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    reads = ('vert_a', 'pos_a', 'mat_a', 'vert_b', 'pos_b', 'mat_b', 'direction')
    writes = ('point_a', 'point_b', 'index_a', 'index_b')
    cx.instructions['DMA'] += len(reads) + len(writes)
    return _conv.Kernel('separated_support_pair', reads, writes, G, cx.instructions, cx.peak, kernel, shapes[:7])
