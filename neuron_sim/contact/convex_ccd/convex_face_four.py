# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched GJK and clipping; planar hull4 reduction.
"""Select complete contact records from a cyclic, masked face contour."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.types import Binding
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="convex_face_four",
    summary="Select complete contact records from a cyclic, masked face contour.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_convex_face_four', ('contour', 'mask', 'dist', 'pos', 'frame'),
                  ('valid', 'contact_dist', 'contact_pos', 'contact_frame'))


def execute_ops(slots, ops):
    def row(ref, group):
        return slots[ref[0]][:, group, ref[1], ref[3]:ref[4]]

    for op, dst, src, index in ops:
        if op == 'face_gather':
            for group in range(slots[dst[0]].shape[1]):
                nisa.nc_n_gather(dst=row(dst, group), data=row(src, group), indices=row(index, group))
        else:
            _convex.execute_ops(slots, ((op, dst, src, index),))


def emit(cx, contour, mask, dist, pos, frame):
    """Borrow [3,W], [1,W], [1,W], [3,W], [9,W] tiles. Return four columns.

    For a fixed diagonal the two triangle areas add. Their bases coincide,
    so the farthest valid vertex on each arc maximizes the planar quad area.
    Enumerating ordered first and third corners covers every cyclic quartet.
    The mask is int32 (0/1); all other inputs are float32. A repeated output
    position is valid only on its first occurrence. Invalid payload is unspecified.
    Lower the caller's context with execute_ops; caller owns all four results.
    """
    width = contour.shape[1]
    if width < 1 or any(tile.shape != (rows, width) for tile, rows in
                        zip((contour, mask, dist, pos, frame), (3, 1, 1, 3, 9), strict=True)):
        raise ValueError('expected equal-width cyclic contour and contact records')
    work = _convex._Work(cx)
    ramp = work.ramp(width)
    remaining = work.op('copy', mask)
    best = work.temp(1, 4)
    valid = cx.temp(1, 4, nl.int32)
    for corner in range(4):
        index = work.index(remaining)
        cx.issue('copy', best.cols(corner), index)
        cx.issue('ge', valid.cols(corner), work.sum(remaining), 1.)
        remaining = work.choose(work.equal(index, ramp), work.op('fill', remaining, 0.), remaining)
        work.keep(best, ramp, remaining)

    maximum = work.op('fill', best.cols(0), -1.)
    points = work.choose(mask, contour, 0.)

    def apex(scores, start, length):
        return work.op('offset', work.index(scores.cols(start, length)), float(start))

    for first in range(width - 3):
        offsets = work.op('sub', points, points.cols(first))
        for third in range(first + 2, width - 1):
            diagonal = offsets.cols(third)
            heights = work.cross(diagonal, offsets)
            scores = work.choose(mask, work.dot(heights, heights), -1.)

            second = apex(scores, first + 1, third - first - 1)
            fourth = apex(scores, third + 1, width - third - 1)
            live = work.op('mul', mask.cols(first), mask.cols(third))
            for index in (second, fourth):
                live = work.op('mul', live, work.point(mask, index, ramp))
            other = work.op('sub', work.point(points, fourth, ramp), work.point(points, second, ramp))
            cross = work.cross(diagonal, other)
            score = work.dot(cross, cross)
            update = work.op('mul', live, work.op('greater', score, maximum))
            cx.issue('copy_if', maximum, score, update)
            for corner, index in enumerate((ramp.cols(first), second, ramp.cols(third), fourth)):
                cx.issue('copy_if', best.cols(corner), index, update)
            work.keep(best, ramp, maximum, offsets, points)
        work.keep(best, ramp, maximum, points)

    indices = work.temp(1, 4, nl.uint32)
    cx.issue('copy', indices, best)
    outputs = [valid]
    for field in (dist, pos, frame):
        out = cx.temp(field.shape[0], 4)
        for axis in range(field.shape[0]):
            cx.ops.append(('face_gather', out.rows(axis, 1).ref(), field.rows(axis, 1).ref(), indices.ref()))
            cx.instructions['GpSimd'] += cx.G
        outputs.append(out)
    work.keep()
    positions = outputs[2]
    for corner in range(1, 4):
        difference = work.op('abs', work.op('sub', positions.cols(0, corner), positions.cols(corner)))
        equal = work.op('le', difference, 0.)
        same = work.op('mul', equal.rows(0, 1), work.op('mul', equal.rows(1, 1), equal.rows(2, 1)))
        unique = work.op('le', work.sum(same), 0.)
        cx.issue('copy', valid.cols(corner), work.op('mul', valid.cols(corner), unique))
        work.keep()
    return tuple(outputs)


def build(m=None, G=1, *, width=None):
    if width is None:
        width = 2 * make_convex(m).padded.face.shape[-1] + 2 if m is not None else 4
    cx = _conv.Context(G)
    fields = [cx.temp(rows, width, nl.int32 if name == 'mask' else nl.float32)
              for rows, name in zip((3, 1, 1, 3, 9), BINDING.reads, strict=True)]
    ports = tuple(tile.slot for tile in emit(cx, *fields))
    specs = tuple(zip(cx.shapes, cx.dtypes, strict=True))
    ops = tuple(cx.ops)
    cx.instructions['DMA'] += len(fields) + len(ports)

    @nki.jit
    def probe(contour, mask, dist, pos, frame):
        slots = [nl.ndarray(shape, dtype, buffer=nl.sbuf) for shape, dtype in specs]
        for index, value in enumerate((contour, mask, dist, pos, frame)):
            nisa.dma_copy(dst=slots[index], src=value)
        execute_ops(slots, ops)
        result = []
        for port in ports:
            value = nl.ndarray(specs[port][0], specs[port][1], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[port])
            result.append(value)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        probe, tuple(cx.shapes[:5]), (np.float32, np.int32, np.float32, np.float32, np.float32))
