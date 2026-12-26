# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched ellipsoid support; fixed-size batched simplices; resident simplex and per-lane masks.
"""Native CCD external sphere–ellipsoid query. No global contact slots."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _frame
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import DisableBit

OPERATOR = Operator(
    name="sphere_ellipsoid_shallow",
    summary="Native convex query for a sphere whose center lies outside an ellipsoid.",
    reference=(),
    kernel=("build", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _replace(cx, target, source, mask):
    for col in range(target.shape[1]):
        cx.issue('copy_if', target.cols(col), source.cols(col), mask)


def _support(cx, direction, size, sphere, origin, rotation):
    local = _math.emit_mat_t_vec(cx, rotation, direction)
    cx.issue('mul', local, size, local)
    unit, length = emit_normalize3(cx, local)
    cx.issue('mul', unit, size, unit)
    world = _math.emit_mat_vec(cx, rotation, unit)
    cx.issue('add', world, world, origin)
    cx.issue('sub', world, sphere, world)
    _math._release(cx, local, unit, length)
    return world


def _ratio(cx, num, den):
    zero = cx.binary('le', den, 0.)
    safe = cx.binary('copy', den)
    one = cx.binary('fill', den, 1.)
    cx.issue('copy_if', safe, one, zero)
    result = emit_div(cx, num, safe)
    _math._release(cx, zero, one, safe)
    return result


def _closest(cx, current, vertices, end):
    """Old hull is already minimized. Test only features incident on the new point.

    Store the winning face in vertex order, repeating its last vertex in
    unused lanes. Strict interior tests automatically discard degenerate faces.
    """
    best = _math.emit_dot3(cx, current, current)
    point = cx.binary('copy', current)
    kept = [cx.binary('copy', vertex) for vertex in vertices]
    if len(kept) < 3:
        kept.append(cx.binary('copy', vertices[-1]))

    def consider(projection, face, admissible=None):
        square = _math.emit_dot3(cx, projection, projection)
        diff = cx.binary('sub', square, best)
        take = cx.binary('le', diff, 0.)
        if admissible is not None:
            cx.issue('mul', take, take, admissible)
        cx.issue('copy_if', best, square, take)
        _replace(cx, point, projection, take)
        for index, dest in enumerate(kept):
            _replace(cx, dest, face[min(index, len(face) - 1)], take)
        _math._release(cx, square, diff, take)

    consider(end, (end,))
    edges = [cx.binary('sub', start, end) for start in vertices]
    heights = []
    for last, (start, edge) in enumerate(zip(vertices, edges, strict=True)):
        square = _math.emit_dot3(cx, edge, edge)
        along = _math.emit_dot3(cx, end, edge)
        cx.issue('neg', along, along)
        fraction = _ratio(cx, along, square)
        inside = cx.binary('greater', square, along)
        reverse = cx.binary('neg', along)
        positive = cx.binary('lt', reverse, 0.)
        cx.issue('mul', inside, inside, positive)
        projection = _math.emit_scale_add(cx, end, fraction, edge)
        consider(projection, (start, end), inside)
        _math._release(cx, square, along, fraction, inside, reverse, positive, projection)
        for first in range(last):
            normal = _math.emit_cross(cx, edges[first], edge)
            height = _math.emit_dot3(cx, normal, end)
            heights.append(height)
            square = _math.emit_dot3(cx, normal, normal)
            scale = _ratio(cx, height, square)
            plane = _math._scale(cx, scale, normal)
            face = (vertices[first], start, end)
            relative = [cx.binary('sub', vertex, plane) for vertex in face]
            inside = cx.binary('fill', height, 1.)
            for side in range(3):
                cross = _math.emit_cross(cx, relative[side], relative[(side + 1) % 3])
                orient = _math.emit_dot3(cx, normal, cross)
                bad = cx.binary('le', orient, 0.)
                cx.issue('sub', bad, inside, bad)
                cx.issue('ge', inside, bad, 1.)
                _math._release(cx, cross, orient, bad)
            consider(plane, face, inside)
            _math._release(cx, normal, square, scale, plane, inside, *relative)
    if len(vertices) == 3:
        old_normal = _math.emit_cross(cx, vertices[1], vertices[2])
        opposite = _math.emit_dot3(cx, vertices[0], old_normal)
        cx.issue('neg', heights[1], heights[1])
        cx.issue('neg', opposite, opposite)
        all_pos = cx.binary('fill', opposite, 1.)
        all_neg = cx.binary('copy', all_pos)
        zero = cx.binary('fill', opposite, 0.)
        for cofactor in (*heights, opposite):
            pos = cx.binary('greater', cofactor, zero)
            neg = cx.binary('lt', cofactor, 0.)
            cx.issue('mul', all_pos, all_pos, pos)
            cx.issue('mul', all_neg, all_neg, neg)
            _math._release(cx, pos, neg)
        cx.issue('add', all_pos, all_pos, all_neg)
        origin = cx.binary('fill', end, 0.)
        _replace(cx, point, origin, all_pos)
        _math._release(cx, old_normal, opposite, all_pos, all_neg, zero, origin)
    _math._release(cx, best, *edges, *heights)
    return point, kept


def emit(cx, radius, size, sphere_pos, ellipsoid_pos, ellipsoid_mat, opt, margin=0.):
    """Borrow one pair per row. Return owned (applicable, valid, dist, pos, frame).

    Only applicable lanes are computed; only valid lanes carry geometry. A
    center inside/on the ellipsoid or a non-separated GJK result no farther
    than ccd_tolerance needs another path. Margin can be a tile or a constant.
    """
    if opt.disableflags & DisableBit.NATIVECCD:
        raise NotImplementedError('native CCD disabled: libccd required')
    pairs = sphere_pos.shape[0]
    for field, width in zip((radius, size, sphere_pos, ellipsoid_pos, ellipsoid_mat), (1, 3, 3, 3, 9), strict=True):
        if field.shape != (pairs, width):
            raise ValueError('expected matching scalar, axes, center, origin and rotation rows')
    constant_margin = not isinstance(margin, _conv.Tile)
    if constant_margin:
        margin = cx.binary('fill', radius, float(margin))
    elif margin.shape != (pairs, 1):
        raise ValueError('expected one margin per pair')
    current = cx.binary('sub', sphere_pos, ellipsoid_pos)
    local = _math.emit_mat_t_vec(cx, ellipsoid_mat, current)
    normalized = emit_div(cx, local, size)
    implicit = _math.emit_dot3(cx, normalized, normalized)
    one = cx.binary('fill', implicit, 1.)
    outside = cx.binary('greater', implicit, one)
    active = cx.binary('copy', outside)
    separated = cx.binary('fill', active, 0.)
    cutoff = cx.binary('add', radius, margin)
    _math._release(cx, local, normalized, implicit, one)
    vertices = []
    direction, length = emit_normalize3(cx, current)
    for iteration in range(opt.ccd_iterations):
        end = _support(cx, direction, size, sphere_pos, ellipsoid_pos, ellipsoid_mat)
        lower = _math.emit_dot3(cx, current, end)
        bound = cx.binary('mul', cutoff, length)
        cx.issue('sub', bound, lower, bound)
        beyond = cx.binary('ge', bound, 0.)
        cx.issue('neg', lower, lower)
        positive = cx.binary('lt', lower, 0.)
        cx.issue('mul', beyond, beyond, positive)
        cx.issue('mul', beyond, beyond, active)
        cx.issue('add', separated, separated, beyond)
        cx.issue('sub', active, active, beyond)
        _math._release(cx, direction, lower, bound, beyond, positive)
        if iteration:
            delta = cx.binary('sub', current, end)
            gain = _math.emit_dot3(cx, current, delta)
            enough = cx.binary('ge', gain, .5 * float(opt.ccd_tolerance)**2)
            cx.issue('mul', active, active, enough)
            point, kept = _closest(cx, current, vertices, end)
            _replace(cx, current, point, active)
            _math._release(cx, *vertices, end, point, delta, gain, enough)
            vertices = kept
        else:
            _replace(cx, current, end, active)
            vertices = [end]
        direction, updated = emit_normalize3(cx, current)
        alive = cx.binary('ge', updated, 1e-15)
        cx.issue('mul', active, active, alive)
        if iteration:
            difference = cx.binary('sub', updated, length)
            change = cx.binary('abs', difference)
            cx.issue('ge', alive, change, 1e-15)
            cx.issue('mul', active, active, alive)
            _math._release(cx, difference, change)
        _math._release(cx, alive, length)
        length = updated
    outward = direction
    near = cx.binary('le', length, float(opt.ccd_tolerance))
    zero = cx.binary('le', separated, 0.)
    cx.issue('mul', near, near, zero)
    supported = cx.binary('greater', outside, near)
    covered = cx.temp(*zero.shape, nl.int32)
    cx.issue('copy', covered, supported)
    dist = cx.binary('sub', length, radius)
    valid = cx.temp(*zero.shape, nl.int32)
    hit = cx.binary('greater', margin, dist)
    cx.issue('mul', zero, zero, supported)
    cx.issue('mul', hit, hit, zero)
    cx.issue('copy', valid, hit)
    half = cx.binary('add', length, radius)
    cx.issue('scale', half, half, -.5)
    pos = _math.emit_scale_add(cx, sphere_pos, half, outward)
    cx.issue('neg', outward, outward)
    frame = cx.temp(current.shape[0], 9)
    _frame(cx, outward, frame)
    _math._release(cx, current, outside, active, separated, cutoff, *vertices, outward, length, near, zero, half)
    _math._release(cx, hit, supported)
    if constant_margin:
        cx.release(margin)
    return covered, valid, dist, pos, frame


def build(model, G=1):
    cx = _conv.Context(G)
    inputs = [cx.temp(1, width) for width in (1, 3, 3, 3, 9, 1)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs[:-1], model.opt, inputs[-1]))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(radius, size, sphere_pos, ellipsoid_pos, ellipsoid_mat, margin):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((radius, size, sphere_pos, ellipsoid_pos, ellipsoid_mat, margin)):
            nisa.dma_copy(dst=slots[index], src=value)
        _conv.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            field = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[slot])
            result.append(field)
        return tuple(result)

    reads = ('radius', 'size', 'sphere_pos', 'ellipsoid_pos', 'ellipsoid_mat', 'margin')
    writes = ('applicable', 'valid', 'dist', 'pos', 'frame')
    cx.instructions['DMA'] += len(reads) + len(writes)
    return _conv.Kernel('sphere_ellipsoid_shallow', reads, writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:len(reads)])
