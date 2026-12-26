"""Inline dense Cholesky, with one independent row-major matrix per (p,g).

The two emitters overwrite their mutable matrix/RHS tiles. Lower the combined
Context stream with execute_ops: AP instructions augment the usual tile operations.
All loops are build-time loops. For nv=27/48/80, factor alone emits
673/1198/1998 instructions; with solve and wrapper DMA: 862/1534/2558.
These include the full inverse square root and its guards, not device timings.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.chol.static import MIN_DIAGONAL
from neuron_sim.types import Binding

BINDING = Binding("_chol", ("matrix", "rhs"), ("lower", "failed", "solution"))


def _pattern(cx, tile, rows, cols, row_stride, col_stride):
    _, group, height, width = cx.shapes[tile.slot]
    pitch = height * width
    return (tile.slot, tile.first * width + tile.col,
            ((group * pitch, 128), (pitch, group), (row_stride, rows), (col_stride, cols)))


def _binary(cx, op, dst, left, right):
    cx.ops.append((op, dst, left, right))
    cx.instructions["Vector"] += 1


def _ap(slots, descriptor):
    index, offset, pattern = descriptor
    return slots[index].ap(pattern=pattern, offset=offset)


def execute_ops(slots, ops):
    for op, dst, left, right in ops:
        if op in ("broadcast_mul", "block_sub"):
            operation = nl.multiply if op == "broadcast_mul" else nl.subtract
            nisa.tensor_tensor(dst=_ap(slots, dst), data1=_ap(slots, left), data2=_ap(slots, right),
                               op=operation, engine=nisa.vector_engine)
        elif op == "rhs_sum":
            nisa.tensor_reduce(dst=_ap(slots, dst), data=_ap(slots, left), op=nl.add, axis=(3,),
                               engine=nisa.vector_engine)
        elif op == "nonpositive":
            nisa.tensor_scalar(dst=_conv._view(slots, dst), data=_conv._view(slots, left), op0=nl.less_equal,
                               operand0=0., engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dst, left, right),))


def emit_factor(cx, matrix, *, after_column=None):
    """Factor a writable square tile in place; return inverse pivots and a 0/1 flag."""
    size, width = matrix.shape
    if size != width or size < 1:
        raise ValueError("expected a nonempty square matrix")
    pitch = cx.shapes[matrix.slot][-1]
    inverse = cx.temp(size, 1)
    failed = cx.temp(1, 1)
    cx.issue("fill", failed, failed, 0.)
    if size > 1:
        scratch = cx.temp(size - 1, size - 1)
    replacement = cx.temp(1, 1)
    cx.issue("fill", replacement, replacement, MIN_DIAGONAL)
    for column in range(size):
        pivot = matrix.rows(column, 1).cols(column)
        bad = cx.temp(1, 1)
        _binary(cx, "nonpositive", bad.ref(), pivot.ref(), None)
        cx.issue("copy_if", failed, bad, bad)
        cx.issue("copy_if", pivot, replacement, bad)
        cx.release(bad)
        scale = emit_rsqrt(cx, pivot)
        cx.issue("copy", inverse.rows(column, 1), scale)
        cx.issue("mul", pivot, pivot, scale)
        tail = size - column - 1
        if tail:
            base = matrix.rows(column + 1, tail)
            below = base.cols(column)
            col = _pattern(cx, below, tail, 1, pitch, 0)
            _binary(cx, "broadcast_mul", col, col, _pattern(cx, scale, tail, 1, 0, 0))
            product = _pattern(cx, scratch, tail, tail, size - 1, 1)
            block = _pattern(cx, base.cols(column + 1), tail, tail, pitch, 1)
            _binary(cx, "broadcast_mul", product, _pattern(cx, below, tail, tail, pitch, 0),
                    _pattern(cx, below, tail, tail, 0, pitch))
            _binary(cx, "block_sub", block, block, product)
            upper = matrix.rows(column, 1).cols(column + 1, tail)
            cx.issue("fill", upper, upper, 0.)
        cx.release(scale)
        if after_column is not None:
            after_column(column, matrix)
    cx.release(replacement)
    if size > 1:
        cx.release(scratch)
    return inverse, failed


def emit_solve(cx, lower, inverse, rhs):
    """Solve in place for all RHS columns; the factor and inverse are read-only."""
    size, count = rhs.shape
    if lower.shape != (size, size) or inverse.shape != (size, 1) or min(size, count) < 1:
        raise ValueError("incompatible factor, inverse diagonal and RHS")
    factor_pitch = cx.shapes[lower.slot][-1]
    rhs_pitch = cx.shapes[rhs.slot][-1]
    if size > 1:
        scratch = cx.temp(size - 1, count)
        total = cx.temp(1, count)
    for column in range(size):
        current = rhs.rows(column, 1)
        row = _pattern(cx, current, 1, count, 0, 1)
        _binary(cx, "broadcast_mul", row, row, _pattern(cx, inverse.rows(column, 1), 1, count, 0, 0))
        length = size - column - 1
        if length:
            edge = lower.rows(column + 1, length).cols(column)
            delta = _pattern(cx, scratch, length, count, count, 1)
            dest = _pattern(cx, rhs.rows(column + 1, length), length, count, rhs_pitch, 1)
            _binary(cx, "broadcast_mul", delta, _pattern(cx, edge, length, count, factor_pitch, 0),
                    _pattern(cx, current, length, count, 0, 1))
            _binary(cx, "block_sub", dest, dest, delta)
    for column in reversed(range(size)):
        length = size - column - 1
        current = rhs.rows(column, 1)
        if length:
            edge = lower.rows(column + 1, length).cols(column)
            product = _pattern(cx, scratch, count, length, size - 1, 1)
            _binary(cx, "broadcast_mul", product, _pattern(cx, edge, count, length, 0, factor_pitch),
                    _pattern(cx, rhs.rows(column + 1, length), count, length, 1, rhs_pitch))
            _binary(cx, "rhs_sum", _pattern(cx, total, count, 1, 1, 0), product, None)
            cx.issue("sub", current, current, total)
        row = _pattern(cx, current, 1, count, 0, 1)
        _binary(cx, "broadcast_mul", row, row, _pattern(cx, inverse.rows(column, 1), 1, count, 0, 0))
    if size > 1:
        cx.release(scratch)
        cx.release(total)
    return rhs


def build(m=None, G=1, *, nv=None, nrhs=1):
    if m is not None:
        size = m.nv if nv is None else nv
        return m.cache((__name__, G, size, nrhs), lambda: build(G=G, nv=size, nrhs=nrhs))
    if type(nv) is not int or type(nrhs) is not int or min(nv, nrhs) < 1:
        raise ValueError("nv and nrhs must be positive build-time integers")
    cx = _conv.Context(G)
    try:
        matrix = cx.temp(nv, nv)
        rhs = cx.temp(nv, nrhs)
        inverse, failed = emit_factor(cx, matrix)
        emit_solve(cx, matrix, inverse, rhs)
        cx.release(inverse)
    except _conv.CapacityError as error:
        raise _conv.CapacityError(f"nv={nv}, nrhs={nrhs}, G={G}: {error}") from error
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    flag_index = failed.slot
    cx.instructions["DMA"] += 5

    @nki.jit
    def kernel(matrix_input, rhs_input):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=matrix_input)
        nisa.dma_copy(dst=slots[1], src=rhs_input)
        execute_ops(slots, ops)
        lower = nl.ndarray(shapes[0], dtype=nl.float32, buffer=nl.shared_hbm)
        flags = nl.ndarray(shapes[flag_index], dtype=nl.int32, buffer=nl.shared_hbm)
        solution = nl.ndarray(shapes[1], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=lower, src=slots[0])
        nisa.dma_copy(dst=flags, src=slots[flag_index])
        nisa.dma_copy(dst=solution, src=slots[1])
        return lower, flags, solution

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.peak, kernel, shapes[:2])
