"""Standalone NKI tangential map for ordered, independent triangles."""

from math import prod
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class TriangleDeformation(NamedTuple):
    gradient: np.ndarray
    reference_area: np.ndarray
    current_area: np.ndarray
    valid: np.ndarray


BINDING = Binding('surface_triangle_deformation', ('reference', 'current'), TriangleDeformation._fields)


def _norm(cx, vector):
    """Scale extreme magnitudes by powers of two before squaring."""
    negative = cx.binary('abs', vector)
    cx.issue('neg', negative, negative)
    maximum = cx.temp(vector.shape[0], 1)
    cx.issue('min_cols', maximum, negative)
    cx.release(negative)
    cx.issue('neg', maximum, maximum)
    small = cx.binary('lt', maximum, 2.**-60)
    large = cx.binary('ge', maximum, 2.**60)
    positive = cx.binary('ge', maximum, 2.**-149)
    cx.release(maximum)
    up = cx.binary('fill', small, 2.**80)
    down = cx.binary('fill', large, 2.**-80)
    scale = cx.select(small, up, 1.)
    cx.issue('copy_if', scale, down, large)
    restore = cx.select(small, down, 1.)
    cx.issue('copy_if', restore, up, large)
    _release(cx, small, large, up, down)
    scaled = _scale(cx, scale, vector)
    cx.release(scale)
    square = emit_dot3(cx, scaled, scaled)
    cx.release(scaled)
    safe = cx.select(positive, square, 1.)
    cx.release(positive)
    inverse = emit_rsqrt(cx, safe)
    cx.issue('mul', square, square, inverse)
    cx.issue('mul', square, square, restore)
    _release(cx, safe, inverse, restore)
    return square


def _edges(cx, vertices):
    origin = vertices.cols(0, 3)
    first = cx.binary('sub', vertices.cols(3, 3), origin)
    second = cx.binary('sub', vertices.cols(6, 3), origin)
    normal = emit_cross(cx, first, second)
    area = _norm(cx, normal)
    cx.release(normal)
    return first, second, area


def emit(cx, reference, current):
    """Borrow two nine-column tiles; return row-major gradient, areas and 0/1 mask."""
    edge01, edge02, ref_area = _edges(cx, reference)
    length = _norm(cx, edge01)
    length02 = _norm(cx, edge02)
    threshold = cx.binary('scale', length, float(np.finfo(np.float32).eps))
    cx.issue('mul', threshold, threshold, length02)
    valid = cx.binary('greater', ref_area, threshold)
    _release(cx, length02, threshold)

    inverse = emit_recip_or(cx, length, valid, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    cx.release(length)
    axis = _scale(cx, inverse, edge01)
    projection = emit_dot3(cx, axis, edge02)
    _release(cx, axis, edge01, edge02)
    height = cx.binary('mul', ref_area, inverse)
    inverse_height = emit_recip_or(cx, height, valid, 0.)
    cx.release(height)

    moved01, moved02, area = _edges(cx, current)
    gradient = cx.temp(reference.shape[0], 6)
    for component in range(3):
        first = gradient.cols(2 * component)
        second = gradient.cols(2 * component + 1)
        cx.issue('mul', first, moved01.cols(component), inverse)
        cx.issue('mul', second, first, projection)
        cx.issue('sub', second, moved02.cols(component), second)
        cx.issue('mul', second, second, inverse_height)
    _release(cx, moved01, moved02, projection, inverse, inverse_height)
    cx.issue('scale', ref_area, ref_area, 0.5)
    cx.issue('scale', area, area, 0.5)
    return gradient, ref_area, area, valid


def build(m=None, G=1, *, rows=1):
    if m is not None:
        return m.cache((__name__, G, rows), lambda: build(None, G, rows=rows))
    cx = Context(G)
    indices = tuple(tile.slot for tile in emit(cx, cx.temp(rows, 9), cx.temp(rows, 9)))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = 2 + len(indices)

    @nki.jit
    def kernel(reference, current):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=reference)
        nisa.dma_copy(dst=slots[1], src=current)
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel, shapes[:2])


def surface_triangle_deformation(reference, current, *, G=1):
    """Simulate float32 (..., 3, 3) faces, broadcasting reference over current."""
    if reference.shape[-2:] != (3, 3) or current.shape[-2:] != (3, 3):
        raise ValueError('expected triangle vertices with shape (..., 3, 3)')
    if reference.dtype != np.float32 or current.dtype != np.float32:
        raise TypeError('expected float32 vertices')
    shape = current.shape[:-2]
    nenv = shape[0] if shape else 1
    rows = prod(shape[1:])
    data = SimpleNamespace(nenv=nenv, reference=np.broadcast_to(reference, current.shape).reshape(nenv, rows, 9),
                           current=current.reshape(nenv, rows, 9))
    kernel = build(G=G, rows=rows or 1)
    outputs = [np.empty((nenv, rows, width), np.float32) for width in (6, 1, 1, 1)]
    if rows:
        for batch, args in enumerate(kernel.batches(data)):
            start = batch * 128 * G
            for target, result in zip(outputs, kernel.simulate_batch(*args), strict=True):
                chunk = target[start:start + 128 * G]
                chunk[:] = result.reshape(128 * G, rows, -1)[:len(chunk)]
    gradient, ref_area, area, valid = outputs
    return TriangleDeformation(gradient.reshape(*shape, 3, 2), ref_area.reshape(shape), area.reshape(shape),
                               valid.reshape(shape).astype(np.bool_))
