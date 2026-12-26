# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: single-prism SAT.
"""Zero-margin local record; vertices and pose are in the same world frame."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.contact.convex_ccd.convex.kernel import _Work, execute_ops
from neuron_sim.contact.convex_ccd.convex_sat.kernel import _range
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _frame
from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.runtime import conv as _conv

OPERATOR = Operator(
    name="hfield_box_prism",
    summary="Zero-margin contact record of one height-field prism against one box.",
    reference=(),
    kernel=("build", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _columns(work, *parts):
    result = work.temp(parts[0].shape[0], sum(part.shape[1] for part in parts))
    start = 0
    for part in parts:
        work.cx.issue('copy', result.cols(start, part.shape[1]), part)
        start += part.shape[1]
    return result


def _gather(work, table, indices):
    return _columns(work, *(table.cols(index) for index in indices))


def _maximum(work, first, second):
    return work.choose(work.op('greater', first, second), first, second)


def _unit(work, vectors):
    square = work.dot(vectors, vectors)
    live = work.op('greater', square, work.op('fill', square, 0.))
    inverse = work.own(emit_rsqrt(work.cx, work.choose(live, square, 1.)))
    return work.op('mul', vectors, inverse), live


def _contact_axis(cx, prism, box, faces, rotations, edges):
    work = _Work(cx)
    axes, live = _unit(work, _columns(work, faces, rotations,
                                     *(work.cross(edges, rotations.cols(axis)) for axis in range(3))))
    low_a, high_a = (work.own(tile) for tile in _range(cx, axes, prism))
    low_b, high_b = (work.own(tile) for tile in _range(cx, axes, box))
    forward = work.op('sub', low_b, high_a)
    backward = work.op('sub', low_a, high_b)
    reverse = work.op('greater', backward, forward)
    gaps = work.choose(live, work.choose(reverse, backward, forward), -3.4e38)
    chosen = work.index(gaps)
    ramp = work.ramp(gaps.shape[1])
    distance = work.point(gaps, chosen, ramp)
    normal = work.point(work.choose(reverse, work.op('neg', axes), axes), chosen, ramp)
    work.keep(distance, normal)
    return distance, normal


def _edge_witness(cx, vertices, starts, ends, planes, origins):
    """Clip all edges in parallel. Select the entry point with least plane violation."""
    work = _Work(cx)
    start = _gather(work, vertices, starts)
    direction = work.op('sub', _gather(work, vertices, ends), start)
    entry = work.op('fill', start.rows(0, 1), 0.)
    for index in range(planes.shape[1]):
        face = planes.cols(index)
        slope = work.dot(direction, face)
        entering = work.op('lt', slope, 0.)
        amount = work.dot(work.op('sub', origins.cols(index), start), face)
        inverse = work.own(emit_recip(cx, work.choose(entering, slope, 1.)))
        bound = work.choose(entering, work.op('mul', amount, inverse), 0.)
        entry = _maximum(work, entry, bound)
        work.keep(entry, start, direction)
    entry = work.extra('clamp01', work.temp(*entry.shape), entry)
    points = work.op('add', start, work.op('mul', direction, entry))
    error = work.op('fill', entry, 0.)
    for index in range(planes.shape[1]):
        error = _maximum(work, error, work.dot(work.op('sub', points, origins.cols(index)), planes.cols(index)))
        work.keep(error, points)
    ramp = work.ramp(points.shape[1])
    choice = work.index(work.op('neg', error))
    point, score = work.point(points, choice, ramp), work.point(error, choice, ramp)
    work.keep(point, score)
    return point, score


def emit(cx, prism, size, center, rotation, source):
    """Borrow [3,6], [3,1], [3,1], [3,3], [1,1] tiles. Return valid, source, dist, pos, frame.

    Prism columns follow MuJoCo ordering (CCW bottom then top); rotation columns
    are the box axes. Source is the caller's int32 prism ID, retained even on misses.
    """
    work = _Work(cx)
    vertices = work.op('sub', prism, center)
    starts = (0, 1, 2, 3, 4, 5, 0, 1, 2)
    ends = (1, 2, 0, 4, 5, 3, 3, 4, 5)
    edges = work.op('sub', _gather(work, vertices, ends), _gather(work, vertices, starts))
    faces, _ = _unit(work, _columns(work, work.cross(edges.cols(1), edges.cols(0)),
                                     work.cross(edges.cols(3), edges.cols(4)),
                                     work.cross(edges.cols(0, 3), edges.cols(6, 3))))
    half = [work.op('mul', rotation.cols(axis), size.rows(axis, 1)) for axis in range(3)]
    signed = [(work.op('neg', side), side) for side in half]
    corners = []
    for index in range(8):
        offsets = [signed[axis][(index >> axis) & 1] for axis in range(3)]
        corners.append(work.op('add', work.op('add', offsets[0], offsets[1]), offsets[2]))
    box = _columns(work, *corners)
    distance, normal = (work.own(tile) for tile in _contact_axis(cx, vertices, box, faces, rotation, edges.cols(0, 7)))
    shift = work.op('mul', normal, work.op('neg', distance))
    moved = work.op('add', box, shift)
    work.keep(vertices, moved, faces, shift, distance, normal)
    planes = _columns(work, rotation, work.op('neg', rotation))
    first, cost_a = (work.own(tile) for tile in _edge_witness(cx, vertices, starts, ends, planes,
                                                             _gather(work, moved, (7, 7, 7, 0, 0, 0))))
    box_edges = [(index, index | bit) for bit in (1, 2, 4) for index in range(8) if not index & bit]
    second, cost_b = (work.own(tile) for tile in _edge_witness(cx, moved, *zip(*box_edges, strict=True), faces,
                                                               _gather(work, vertices, (0, 3, 0, 1, 2))))
    touch = work.choose(work.op('greater', cost_a, cost_b), second, first)
    midpoint = work.op('add', center, work.op('sub', touch, work.op('scale', shift, .5)))
    valid = work.op('lt', distance, 0.)
    frame = work.temp(1, 9)
    _frame(cx, _columns(work, *(normal.rows(axis, 1) for axis in range(3))), frame)
    origin = work.temp(1, 1, nl.int32)
    cx.issue('copy', origin, source)
    work.keep(valid, origin, distance, midpoint, frame)
    return valid, origin, distance, midpoint, frame


def build(m=None, G=1):
    cx = _conv.Context(G)
    reads = ('prism', 'size', 'center', 'rotation', 'source')
    inputs = [cx.temp(rows, width, nl.int32 if name == 'source' else nl.float32)
              for name, (rows, width) in zip(reads, ((3, 6), (3, 1), (3, 1), (3, 3), (1, 1)), strict=True)]
    refs = tuple(tile.ref() for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(prism, size, center, rotation, source):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((prism, size, center, rotation, source)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        outputs = []
        for ref in refs:
            value = _conv._view(slots, ref)
            out = nl.ndarray(value.shape, value.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=value)
            outputs.append(out)
        return tuple(outputs)

    cx.instructions['DMA'] += 10
    return _conv.Kernel('hfield_box_prism', reads, ('valid', 'source', 'dist', 'pos', 'frame'), G,
                        cx.instructions, cx.peak, kernel, shapes[:5], ('float32',) * 4 + ('int32',))
