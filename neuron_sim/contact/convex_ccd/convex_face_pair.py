# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched hull pairs; batched GJK and clipping; batched support; single convex face pair.
"""Fused zero-margin face/face branch for convex hulls with uniform face arity."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.contact.convex_ccd import convex_face_four as _convex_face_four
from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere.kernel import _frame
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex.static import tables
from neuron_sim.types import Binding
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="convex_face_pair",
    summary="Fused zero-margin face/face branch for convex hulls with uniform face arity.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_convex_face_pair', ('vert_a', 'vert_b', 'normal_a', 'normal_b', 'geom_xpos', 'geom_xmat'),
                  ('valid', 'cand_dist', 'cand_pos', 'cand_frame'))
execute_ops = _convex_face_four.execute_ops


def _rotate(cx, vectors, matrix):
    work = _convex._Work(cx)
    result = work.temp(*vectors.shape)
    for row in range(3):
        terms = [work.op('mul', vectors.rows(axis, 1), matrix.cols(3 * row + axis)) for axis in range(3)]
        cx.issue('add', result.rows(row, 1), work.op('add', *terms[:2]), terms[2])
        work.keep(result)
    return result


def _select(cx, faces, points, normals, other, reference=None):
    work = _convex._Work(cx)
    polygon = work.temp(3, len(faces[0]))
    normal = work.temp(3, 1)
    for index, face in enumerate(faces):
        axis = normals.cols(index)
        if reference is None:
            score = work.temp(1, 1)
            cx.issue('min_cols', score, work.dot(axis, work.op('sub', other, points.cols(int(face[0])))))
        else:
            score = work.op('neg', work.dot(axis, reference))
        if index == 0:
            best = work.op('copy', score)
        else:
            take = work.op('greater', score, best)
            cx.issue('copy_if', best, score, take)
        for target, source in [(normal, axis), *((polygon.cols(col), points.cols(int(vertex)))
                                                  for col, vertex in enumerate(face))]:
            if index == 0:
                cx.issue('copy', target, source)
            else:
                cx.issue('copy_if', target, source, work.expand(take, target.shape))
        work.keep(best, polygon, normal)
    work.keep(polygon, normal)
    return polygon, normal


def _clip_side(cx, polygon, count, start, end, normal):
    work = _convex._Work(cx)
    width = polygon.shape[1]
    ramp = work.ramp(width)
    plane = work.cross(work.op('sub', end, start), normal)
    plane = work.op('mul', plane, work.own(emit_rsqrt(cx, work.dot(plane, plane))))
    height = work.dot(plane, work.op('sub', polygon, start))
    live = work.op('greater', count, ramp)
    successor = work.temp(3, width)
    cx.issue('copy', successor.cols(0, width-1), polygon.cols(1, width-1))
    cx.issue('copy', successor.cols(width-1), polygon.cols(0))
    wrap = work.equal(work.op('offset', ramp, 1.), count)
    successor = work.choose(wrap, work.expand(polygon.cols(0), successor.shape), successor)
    other = work.dot(plane, work.op('sub', successor, start))
    inside, following = (work.op('lt', work.op('neg', value), 1e-15) for value in (height, other))
    crosses = work.op('abs', work.op('sub', inside, following))
    denominator = work.choose(crosses, work.op('sub', height, other), 1.)
    fraction = work.op('mul', height, work.own(emit_recip(cx, denominator)))
    crosses = work.op('mul', work.op('mul', crosses, live),
                      work.op('mul', work.op('ge', fraction, 0.), work.op('le', fraction, 1.)))
    intersection = work.op('add', polygon, work.op('mul', fraction, work.op('sub', successor, polygon)))
    following = work.op('mul', live, following)
    result = work.temp(3, width + 1)
    cx.issue('fill', result, result, 0.)
    destinations = work.ramp(width + 1)
    used = work.op('fill', count, 0.)
    for col in range(width):
        for field, mask in ((intersection, crosses), (successor, following)):
            enabled = mask.cols(col)
            write = work.op('mul', enabled, work.equal(used, destinations))
            cx.issue('copy_if', result, work.expand(field.cols(col), result.shape), work.expand(write, result.shape))
            cx.issue('add', used, used, enabled)
            work.keep(intersection, crosses, successor, following, result, destinations, used)
    work.keep(result, used)
    return result, used


def emit(cx, faces_a, faces_b, vert_a, vert_b, normal_a, normal_b, xpos, xmat):
    """Borrow local [3,V/F] geometry and the pair's [2,3/9] poses; faces are static topology."""
    work = _convex._Work(cx)
    first, second = xmat.rows(0, 1), xmat.rows(1, 1)
    vertices = work.own(_rotate(cx, vert_a, first))
    moving = work.own(_rotate(cx, vert_b, second))
    origin = work.temp(3, 1)
    for axis in range(3):
        cx.issue('copy', origin.rows(axis, 1), xpos.rows(0, 1).cols(axis))
        delta = work.op('sub', xpos.rows(1, 1).cols(axis), origin.rows(axis, 1))
        row = moving.rows(axis, 1)
        cx.issue('add', row, row, work.expand(delta, row.shape))
    ref, normal = map(work.own, _select(cx, faces_a, vertices, work.own(_rotate(cx, normal_a, first)), moving))
    polygon, incident = map(work.own, _select(cx, faces_b, moving, work.own(_rotate(cx, normal_b, second)),
                                             vertices, normal))
    direction = work.op('neg', incident)
    count = work.op('fill', normal.rows(0, 1), float(polygon.shape[1]))
    for side in range(ref.shape[1]):
        work.keep(origin, ref, normal, direction, polygon, count)
        polygon, count = map(work.own, _clip_side(cx, polygon, count, ref.cols(side),
                                                 ref.cols((side + 1) % ref.shape[1]), normal))
    height = work.dot(work.op('sub', polygon, ref.cols(0)), normal)
    dist = work.op('mul', height, work.op('abs', work.dot(normal, direction)))
    witness = work.op('sub', polygon, work.op('mul', height, normal))
    pos = work.op('add', origin, work.op('add', witness, work.op('mul', work.op('scale', dist, .5), direction)))
    width = polygon.shape[1]
    mask = work.temp(1, width, nl.int32)
    cx.issue('mul', mask, work.op('greater', count, work.ramp(width)), work.op('lt', dist, 0.))
    axis_row, frame_row, frame = work.temp(1, 3), work.temp(1, 9), work.temp(9, width)
    for axis in range(3):
        cx.issue('copy', axis_row.cols(axis), direction.rows(axis, 1))
    _frame(cx, axis_row, frame_row)
    for axis in range(9):
        cx.issue('copy', frame.rows(axis, 1), work.expand(frame_row.cols(axis), (1, width)))
    work.keep(polygon, mask, dist, pos, frame)
    result = _convex_face_four.emit(cx, polygon, mask, dist, pos, frame)
    work.keep()
    return result


def build(m, G=1):
    ((_, _, _, hull_a, hull_b, face_a, face_b, _),) = tables(m)
    if any((face.count != face.face.shape[1]).any() for face in (face_a, face_b)):
        raise ValueError('face pair requires uniform arity on each hull')
    cx = _conv.Context(G)
    specs = ((3, len(hull_a.vert)), (3, len(hull_b.vert)), (3, len(face_a.face)), (3, len(face_b.face)), (2, 3), (2, 9))
    fields = [cx.temp(*shape) for shape in specs]
    ports = tuple(tile.slot for tile in emit(cx, face_a.face, face_b.face, *fields))
    slotspec = tuple(zip(cx.shapes, cx.dtypes, strict=True))
    ops = tuple(cx.ops)
    cx.instructions['DMA'] += len(fields) + len(ports)

    @nki.jit
    def probe(vert_a, vert_b, normal_a, normal_b, xpos, xmat):
        slots = [nl.ndarray(shape, dtype, buffer=nl.sbuf) for shape, dtype in slotspec]
        for index, value in enumerate((vert_a, vert_b, normal_a, normal_b, xpos, xmat)):
            nisa.dma_copy(dst=slots[index], src=value)
        execute_ops(slots, ops)
        result = []
        for port in ports:
            value = nl.ndarray(*slotspec[port], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[port])
            result.append(value)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        probe, tuple(cx.shapes[:len(fields)]))
