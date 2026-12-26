# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched triangle witnesses.
"""Nearest subface of three supplied support pairs, entirely in SBUF."""

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.convex_ccd.convex.kernel import _Work
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or


def _plane(cx, vertices):
    work = _Work(cx)
    anchors = work.own(_conv.gather_static(cx, vertices, (1, 0, 2)))
    sides = work.op('sub', work.own(_conv.gather_static(cx, vertices, (2, 1, 2))),
                    work.own(_conv.gather_static(cx, vertices, (1, 0, 0))))
    normals = work.own(_math.emit_cross(cx, sides, work.own(_conv.gather_static(cx, sides, (1, 2, 0)))))
    square = work.own(_math.emit_dot3(cx, normals, normals))
    height = work.own(_math.emit_dot3(cx, normals, anchors))
    zero = work.op('fill', square, 0.)
    valid = work.op('greater', square, zero)
    safe = work.choose(valid, square, 1.)
    points = work.own(_math._scale(cx, work.own(emit_div(cx, height, safe)), normals))
    usable = work.op('mul', work.op('greater', square, work.op('fill', square, 1e-15)),
                     work.op('greater', work.op('abs', height), zero))
    stop = work.op('add', usable, work.op('le', valid, 0.))

    def pick(values):
        choice = work.choose(stop.rows(1, 1), values.rows(1, 1), values.rows(2, 1))
        return work.choose(stop.rows(0, 1), values.rows(0, 1), choice)

    projection = work.own(_math._join(cx, *(pick(points.cols(axis)) for axis in range(3))))
    normal = work.op('copy', normals.rows(1, 1))
    success = pick(valid)
    work.keep(projection, normal, success)
    return projection, normal, success


def _face(cx, vertices):
    work = _Work(cx)
    projection, normal, valid = (work.own(tile) for tile in _plane(cx, vertices))
    zero = work.op('fill', valid, 0.)
    relative = [work.op('sub', vertices.rows(index, 1), projection) for index in range(3)]
    magnitude = work.op('abs', normal)
    use_y = work.op('greater', magnitude.cols(1), magnitude.cols(0))
    use_z = work.op('greater', magnitude.cols(2), work.choose(use_y, magnitude.cols(1), magnitude.cols(0)))

    head = [work.choose(use_z, vector.cols(0), work.choose(use_y, vector.cols(2), vector.cols(1)))
            for vector in relative]
    tail = [work.choose(use_z, vector.cols(1), work.choose(use_y, vector.cols(0), vector.cols(2)))
            for vector in relative]
    areas = [work.op('sub', work.op('mul', head[start], tail[end]), work.op('mul', tail[start], head[end]))
             for start, end in ((1, 2), (2, 0), (0, 1))]
    minor = work.choose(use_z, normal.cols(2), work.choose(use_y, normal.cols(1), normal.cols(0)))
    negative = work.op('lt', minor, 0.)
    valid = work.op('mul', valid, work.op('greater', work.op('abs', minor), zero))
    signed = [work.choose(negative, work.op('neg', area), area) for area in areas]
    inside = [work.op('mul', valid, work.op('greater', area, zero)) for area in signed]
    face = work.op('mul', work.op('mul', inside[0], inside[1]), inside[2])
    total = work.op('add', work.op('add', areas[0], areas[1]), areas[2])
    inverse_area = work.own(emit_recip_or(cx, total, face, 0.))
    weights = work.own(_math._join(cx, *(work.op('mul', area, inverse_area) for area in areas)))
    work.keep(weights, *inside)
    return weights, inside


def _edges(cx, vertices):
    work = _Work(cx)
    start = work.own(_conv.gather_static(cx, vertices, (1, 0, 0)))
    end = work.own(_conv.gather_static(cx, vertices, (2, 2, 1)))
    delta = work.op('sub', end, start)
    square = work.own(_math.emit_dot3(cx, delta, delta))
    valid = work.op('ge', square, 1e-30)
    inverse = work.own(emit_recip_or(cx, square, valid, 0.))
    left = work.op('mul', work.own(_math.emit_dot3(cx, end, delta)), inverse)
    right = work.op('mul', work.own(_math.emit_dot3(cx, start, work.op('neg', delta))), inverse)
    zero = work.op('fill', left, 0.)
    at_start = work.op('greater', left, zero)
    interior = work.op('mul', at_start, work.op('greater', right, zero))
    left = work.choose(interior, left, at_start)
    right = work.choose(interior, right, work.op('le', at_start, 0.))
    closest = work.op('add', work.own(_math._scale(cx, left, start)), work.own(_math._scale(cx, right, end)))
    distance = work.own(_math.emit_dot3(cx, closest, closest))
    work.keep(left, right, distance)
    return left, right, distance


def _witness(cx, weights, support):
    work = _Work(cx)
    terms = [work.own(_math._scale(cx, weights.cols(index), support.rows(index, 1))) for index in range(3)]
    result = work.op('add', work.op('add', terms[0], terms[1]), terms[2])
    work.keep(result)
    return result


def emit(cx, support_a, support_b):
    """Borrow two [128,G,3,3] tiles; return owned weights, A, B ([128,G,1,3])."""
    if support_a.shape != (3, 3) or support_b.shape != (3, 3):
        raise ValueError('expected three paired xyz support points')
    work = _Work(cx)
    vertices = work.op('sub', support_a, support_b)
    weights, inside = _face(cx, vertices)
    left, right, distance = _edges(cx, vertices)
    for tile in (*inside, left, right, distance):
        work.own(tile)
    zero = work.op('fill', weights.cols(0), 0.)
    best = work.op('fill', zero, float('inf'))
    for opposite, (start, end) in enumerate(((1, 2), (0, 2), (0, 1))):
        score = distance.rows(opposite, 1)
        take = work.op('mul', work.op('le', inside[opposite], 0.), work.op('greater', best, score))
        for index, value in ((opposite, zero), (start, left.rows(opposite, 1)), (end, right.rows(opposite, 1))):
            cx.issue('copy_if', weights.cols(index), value, take)
        best = work.choose(take, score, best)
    work.keep()
    return weights, _witness(cx, weights, support_a), _witness(cx, weights, support_b)
