"""Resident SAT queries; use _convex.execute_ops to lower the caller's Context.

Tables are [128,G,component,slot], endpoints and adjacent normals use six
component rows (first xyz then second xyz). Masks are [128,G,1,slot].
Inputs are borrowed; each returned field is a fresh whole tile.
"""

import nki.language as nl

from neuron_sim.contact.convex_ccd.convex.kernel import _Work
from neuron_sim.contact.convex_ccd.convex_sat.static import EDGE_NORM2_MIN, FACE_COS_LIMIT, INVALID_OVERLAP

_BLOCK = 32
_FACTOR = 1. - 16 * 2.**-23


def _unit(work, vector):
    """Reconstruct the rounded length, then share one rounded reciprocal."""
    square = work.dot(vector, vector)
    safe = work.choose(work.op('le', square, 0.), work.op('fill', square, 1.), square)
    root = work.op('rsqrt_exact', safe)
    factor = work.choose(work.op('lt', safe, float('inf')), root, 1.)
    length = work.op('mul', safe, factor)
    inverse = work.op('recip_exact', length)
    return work.op('mul', vector, inverse), square


def _winner(parent, cost, *fields, previous=None):
    """Continue the ordered scan, never restarting at a tile boundary."""
    work = _Work(parent.cx)
    scaled = work.op('scale', cost, _FACTOR)
    negative = work.op('lt', cost, 0.)
    lower = work.choose(negative, cost, scaled)
    upper = work.choose(negative, scaled, cost)
    tables = (cost, *fields)
    if previous is None:
        initial = tuple(table.cols(0) for table in tables)
        limit = work.op('copy', lower.cols(0))
    else:
        initial = previous
        best = initial[0]
        limit = work.choose(work.op('lt', best, 0.), best, work.op('scale', best, _FACTOR))
    state = tuple(work.op('copy', value) for value in initial)
    for slot in range(int(previous is None), cost.shape[1]):
        better = work.op('greater', limit, upper.cols(slot))
        parent.cx.issue('copy_if', limit, lower.cols(slot), better)
        for value, table in zip(state, tables, strict=True):
            parent.cx.issue('copy_if', value, table.cols(slot), work.expand(better, value.shape))
        work.keep(lower, upper, limit, *state)
    work.keep(*state)
    return tuple(parent.own(value) for value in state)


def _range(cx, axes, vertices, mask=None):
    work = _Work(cx)
    low = high = None
    for index in range(vertices.shape[1]):
        proj = work.dot(axes, vertices.cols(index))
        lower = upper = proj
        if mask is not None:
            lower = work.choose(mask.cols(index), proj, float('inf'))
            upper = work.choose(mask.cols(index), proj, -float('inf'))
        if low is not None:
            lower = work.choose(work.op('greater', low, lower), lower, low)
            upper = work.choose(work.op('greater', upper, high), upper, high)
        low, high = lower, upper
        work.keep(low, high)
    return low, work.op('copy', high) if low is high else high


def _integer(work, value):
    result = work.temp(*value.shape, nl.int32)
    work.cx.issue('copy', result, value)
    return result


def emit_sat_box_box(cx, vertices_a, vertices_b, normals_a, normals_b, edge_dir_a, edge_dir_b, *, axis_index=None):
    """Return axis, sign and edge flag; optionally copy the winning slot into axis_index."""
    work = _Work(cx)
    axes = work.temp(3, 21)
    square = work.temp(1, 9)
    for offset, normals in ((0, normals_a), (6, normals_b)):
        cx.issue('copy', axes.cols(offset, 6), normals)
    for index in range(3):
        axis, norm2 = _unit(work, work.cross(edge_dir_a, edge_dir_b.cols(index)))
        cx.issue('copy', axes.cols(12 + 3 * index, 3), axis)
        cx.issue('copy', square.cols(3 * index, 3), norm2)
        work.keep(axes, square)
    low_a, high_a = _range(cx, axes, vertices_a)
    low_b, high_b = _range(cx, axes, vertices_b)
    forward = work.op('sub', high_a, low_b)
    reverse = work.op('sub', high_b, low_a)
    for tile in (low_a, high_a, low_b, high_b):
        cx.release(tile)
    flip = work.op('greater', forward, reverse)
    cost = work.choose(flip, reverse, forward)
    invalid = work.op('lt', square, EDGE_NORM2_MIN)
    cx.issue('copy_if', cost.cols(12, 9), work.op('fill', square, INVALID_OVERLAP), invalid)
    ramp = work.ramp(21)
    signs = work.choose(flip, work.op('fill', flip, -1.), 1.)
    fields = cost, ramp, axes, signs
    faces = _winner(work, *(field.cols(0, 12) for field in fields))
    face = faces[2]
    _, index, axis, sign = _winner(work, *(field.cols(12, 9) for field in fields), previous=faces)
    if axis_index is not None:
        cx.issue('copy', axis_index, index)
    distinct = work.op('lt', work.op('abs', work.dot(axis, face)), FACE_COS_LIMIT)
    edge = work.op('mul', work.op('ge', index, 12.), distinct)
    result = axis, _integer(work, sign), _integer(work, edge)
    work.keep(*result)
    return result


def _faces(cx, vertices_a, vertices_b, normals_a, normals_b, vmask_a, vmask_b, fmask_a, fmask_b):
    work = _Work(cx)
    state = any_sep = None
    for normals, mask, negate in ((normals_a, fmask_a, False), (normals_b, fmask_b, True)):
        for start in range(0, normals.shape[1], _BLOCK):
            width = min(_BLOCK, normals.shape[1] - start)
            axes = normals.cols(start, width)
            if negate:
                axes = work.op('neg', axes)
            low_a, high_a = _range(cx, axes, vertices_a, vmask_a)
            low_b, high_b = _range(cx, axes, vertices_b, vmask_b)
            dist = work.op('sub', high_a, low_b)
            for tile in (low_a, high_a, low_b, high_b):
                cx.release(tile)
            negative = work.op('lt', dist, 0.)
            cost = work.choose(negative, work.op('fill', dist, INVALID_OVERLAP), dist)
            if mask is not None:
                valid = mask.cols(start, width)
                cost = work.choose(valid, cost, float('inf'))
                negative = work.choose(valid, negative, 0.)
            state = _winner(work, cost, axes, previous=state)
            separated = work.sum(negative)
            if any_sep is not None:
                separated = work.op('add', any_sep, separated)
            any_sep = separated
            work.keep(*state, any_sep)
    best, axis = state
    flag = _integer(work, work.op('ge', any_sep, 1.))
    work.keep(axis, best, flag)
    return axis, best, flag


def _edge_block(cx, center, edges_a, edge_b, cones_a, cone_b, mask_a, mask_b, start, index_b, previous):
    work = _Work(cx)
    first, second = cones_a.rows(0, 3), cones_a.rows(3, 3)
    third, fourth = work.op('neg', cone_b.rows(0, 3)), work.op('neg', cone_b.rows(3, 3))
    ba, dc = work.cross(second, first), work.cross(fourth, third)
    cba, dba = work.dot(third, ba), work.dot(fourth, ba)
    adc, bdc = work.dot(first, dc), work.dot(second, dc)
    valid = work.op('mul', work.op('lt', work.op('mul', cba, dba), 0.), work.op('lt', work.op('mul', adc, bdc), 0.))
    valid = work.op('mul', valid, work.op('lt', work.op('neg', work.op('mul', cba, bdc)), 0.))
    work.keep(valid)
    start_a, start_b = edges_a.rows(0, 3), edge_b.rows(0, 3)
    dir_a, _ = _unit(work, work.op('sub', start_a, edges_a.rows(3, 3)))
    dir_b, _ = _unit(work, work.op('sub', start_b, edge_b.rows(3, 3)))
    axis, square = _unit(work, work.cross(dir_a, dir_b))
    inward = work.op('le', work.dot(axis, work.op('sub', start_a, center)), 0.)
    axis = work.choose(inward, work.op('neg', axis), axis)
    valid = work.op('mul', valid, work.op('ge', square, EDGE_NORM2_MIN))
    for mask in (mask_a, mask_b):
        if mask is not None:
            valid = work.op('mul', valid, mask)
    cost = work.choose(valid, work.op('neg', work.dot(axis, work.op('sub', start_b, start_a))), float('inf'))
    width = cost.shape[1]
    pairs = work.temp(2, width)
    cx.issue('offset', pairs.rows(0, 1), work.ramp(width), float(start))
    cx.issue('fill', pairs.rows(1, 1), cost, float(index_b))
    result = _winner(work, cost, pairs, axis, previous=previous)
    work.keep(*result)
    return result


def emit_sat_gaussmap(cx, centroid_a, faces_a, faces_b, vertices_a, vertices_b, normals_a, normals_b,
                      edges_a, edges_b, edge_face_normals_a, edge_face_normals_b, vert_mask_a=None,
                      vert_mask_b=None, face_mask_a=None, face_mask_b=None, edge_mask_a=None, edge_mask_b=None):
    """Return face axis/depth, (A,B) edge indices, edge distance/axis, separated face flag.

    Face polygons are unused. Omitted masks mean all slots are valid.
    """
    face, depth, separated = _faces(cx, vertices_a, vertices_b, normals_a, normals_b, vert_mask_a, vert_mask_b,
                                    face_mask_a, face_mask_b)
    work = _Work(cx)
    state = None
    for index_b in range(edges_b.shape[1]):
        for start in range(0, edges_a.shape[1], _BLOCK):
            width = min(_BLOCK, edges_a.shape[1] - start)
            state = _edge_block(cx, centroid_a, edges_a.cols(start, width), edges_b.cols(index_b),
                edge_face_normals_a.cols(start, width), edge_face_normals_b.cols(index_b),
                None if edge_mask_a is None else edge_mask_a.cols(start, width),
                None if edge_mask_b is None else edge_mask_b.cols(index_b), start, index_b, state)
            for tile in state:
                work.own(tile)
            work.keep(*state)
    best, best_pair, axis = state
    distance, pair = work.op('neg', best), work.temp(1, 2, nl.int32)
    for component in range(2):
        cx.issue('copy', pair.cols(component), best_pair.rows(component, 1))
    work.keep(distance, pair, axis)
    return face, depth, pair, distance, axis, separated
