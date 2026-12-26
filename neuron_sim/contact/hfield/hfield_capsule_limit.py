# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_driver.c (MuJoCo 4.1.0).
# Changes: resident prism reductions; retain prism indices.
"""Pair-local deepest-then-farthest selection in original prism order."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv

OPERATOR = Operator(
    name="hfield_capsule_limit",
    summary="Pair-local deepest-then-farthest selection of height-field capsule records in prism order.",
    reference=(),
    kernel=("build", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for op, dest, left, right in ops:
        if op == 'prism_ids':
            dst = _conv._view(slots, dest)
            nisa.iota(dst=dst, pattern=[[0, dst.shape[1]], [1, dst.shape[2]]])
        elif op in ('prism_min', 'prism_max', 'prism_sum'):
            func = nl.min if op == 'prism_min' else nl.max if op == 'prism_max' else nl.add
            nisa.tensor_reduce(dst=_conv._view(slots, dest), op=func, data=_conv._view(slots, left), axis=(2, 3))
        elif op in ('prism_equal', 'prism_delta', 'prism_nearest'):
            dst = _conv._view(slots, dest)
            rhs = _conv._view(slots, right)
            if op != 'prism_nearest':
                rhs = rhs.broadcast(2, dst.shape[2])
            func = nl.equal if op == 'prism_equal' else nl.subtract if op == 'prism_delta' else nl.minimum
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left), data2=rhs, op=func,
                               engine=nisa.vector_engine)
        else:
            lower(slots, ((op, dest, left, right),))


def emit(cx, valid, geom, dist, pos, frame):
    """Return (keep, source, geom, dist, pos, frame); payloads alias borrowed sparse records."""
    count = valid.shape[0]
    for field, width in zip((valid, geom, dist, pos, frame), (1, 2, 1, 3, 9), strict=True):
        if field.shape != (count, width):
            raise ValueError('expected one local record per prism')

    def issue(op, dst, left=None, right=None):
        cx.ops.append((op, dst.ref(), left.ref() if left else None, right.ref() if right else None))
        cx.instructions['GpSimd' if op == 'prism_ids' else 'Vector'] += 1

    source = cx.temp(count, 1, nl.int32)
    keep = cx.temp(count, 1)
    if not count:
        return keep, source, geom, dist, pos, frame
    ids = cx.temp(count, 1)
    issue('prism_ids', ids)
    if count <= 50:
        cx.issue('copy', keep, valid)
    else:
        remaining = cx.binary('copy', valid)
        score = cx.select(valid, dist, float('inf'))
        nearest = cx.temp(count, 1)
        cx.issue('fill', nearest, nearest, float('inf'))
        best = cx.temp(1, 1)
        take = cx.temp(count, 1)
        for step in range(50):
            issue('prism_min' if step == 0 else 'prism_max', best, score)
            issue('prism_equal', take, score, best)
            cx.issue('mul', take, take, remaining)
            candidates = cx.select(take, ids, count)
            issue('prism_min', best, candidates)
            cx.release(candidates)
            issue('prism_equal', take, ids, best)
            cx.issue('sub', remaining, remaining, take)
            if step < 49:
                for axis in range(3):
                    coord = pos.cols(axis)
                    chosen = cx.select(take, coord, 0.)
                    issue('prism_sum', best, chosen)
                    issue('prism_delta', chosen, coord, best)
                    cx.issue('mul', chosen, chosen, chosen)
                    if axis == 0:
                        cx.issue('copy', score, chosen)
                    else:
                        cx.issue('add', score, score, chosen)
                    cx.release(chosen)
                issue('prism_nearest', nearest, nearest, score)
                cx.issue('fill', score, score, -1.)
                cx.issue('copy_if', score, nearest, remaining)
        cx.issue('sub', keep, valid, remaining)
        for tile in (remaining, score, nearest, best, take):
            cx.release(tile)
    cx.issue('fill', source, source, -1)
    origins = cx.temp(count, 1, nl.int32)
    cx.issue('copy', origins, ids)
    cx.issue('copy_if', source, origins, keep)
    cx.release(origins)
    cx.release(ids)
    return keep, source, geom, dist, pos, frame


def build(count, G=1):
    """Standalone tensor ports for validating the inline operation without a public segment."""
    cx = _conv.Context(G)
    reads = ('valid', 'geom', 'dist', 'pos', 'frame')
    writes = ('keep', 'source', *reads[1:])
    inputs = [cx.temp(count, width, nl.int32 if name == 'geom' else nl.float32)
              for name, width in zip(reads, (1, 2, 1, 3, 9), strict=True)]
    refs = tuple(tile.ref() for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(valid, geom, dist, pos, frame):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((valid, geom, dist, pos, frame)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        result = []
        for ref in refs:
            value = _conv._view(slots, ref)
            out = nl.ndarray(value.shape, value.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=value)
            result.append(out)
        return tuple(result)

    cx.instructions['DMA'] += len(reads) + len(writes)
    return _conv.Kernel('hfield_capsule_limit', reads, writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:len(reads)], ('float32', 'int32', 'float32', 'float32', 'float32'))
