# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis, static loops; specialized simplex, EPA and edge clipping.
"""Generate native capsule contacts in directed cap-clipping order."""

from math import cos, pi, sin

import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase import native_capsule_cylinder_pair as native
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _column, _frame

OPERATOR = Operator(
    name="capsule_cylinder_candidate_order",
    summary="Native capsule-cylinder contact candidates in directed cap-clipping order.",
    reference=(),
    kernel=("execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

execute_ops = native.execute_ops


def _edge_order(work, lower, upper, extent):
    """Track the first vertex of the closed collinear polygon, initially [lo, hi].

    Each plane emits the crossing then the following inside vertex. Each end
    therefore forms one cyclic run, with two copies once clipped. If the head
    is outside, the first crossing replaces it and its other copy is last.
    Otherwise advance one vertex, wrapping to the opposite run when needed.
    """
    op = work.op
    lo, hi = work.constant(-extent), work.constant(extent)
    high_first = work.constant(0.)
    remaining = work.constant(1.)
    for index in range(lower.shape[1]):
        cut_lo = op('greater', lower.cols(index), lo)
        cut_hi = op('greater', hi, upper.cols(index))
        lo = work.choose(cut_lo, lower.cols(index), lo)
        hi = work.choose(cut_hi, upper.cols(index), hi)
        outside = work.choose(high_first, cut_hi, cut_lo)
        opposite = op('offset', work.choose(high_first, op('greater', lo, work.constant(-extent)),
                                             op('lt', hi, extent)), 1.)
        advance = op('mul', op('le', outside, 0.), op('le', remaining, 1.))
        high_first = work.choose(advance, op('le', high_first, 0.), high_first)
        remaining = work.choose(advance, opposite, work.choose(outside, work.constant(1.),
                                                              op('offset', remaining, -1.)))
    return high_first


def _clip(work, center, axis, extent, radius, half, margin, cap, side, eligible):
    """Intersect the directed two-edge loop with all sixteen cap half-planes."""
    op = work.op
    shift = tuple(op('sub', val, origin) for val, origin in zip(cap, center, strict=True))
    anchor = work.along(cap, op('neg', work.dotv(axis, shift)), axis)
    angles = [(col + .5) * pi / 8 for col in range(16)]
    cosine, sine = work.table([cos(val) for val in angles]), work.table([sin(val) for val in angles])
    sine = op('mul', sine, op('neg', side))
    along = op('add', op('mul', cosine, axis[0]), op('mul', sine, axis[1]))
    offset = op('add', op('mul', cosine, anchor[0]), op('mul', sine, anchor[1]))
    slack = op('offset', op('neg', offset), radius * cos(pi / 16))
    bound = op('mul', slack, work.inverse(along))
    upper = work.choose(op('ge', along, 2.**-126), bound, extent)
    lower = work.choose(op('le', along, -2.**-126), bound, -extent)
    high_first = _edge_order(work, lower, upper, extent)
    hi = work.minimum(upper)
    lo = op('neg', work.minimum(op('neg', lower)))
    lo = work.choose(op('lt', lo, -extent), work.constant(-extent), lo)
    hi = work.choose(op('le', hi, extent), hi, extent)
    parallel = op('mul', op('le', op('abs', along), 0.), op('lt', slack, -1e-15))
    inside = op('mul', op('le', work.sum(parallel), 0.), op('le', op('sub', lo, hi), 0.))
    eligible = op('mul', op('mul', eligible, inside), op('lt', op('abs', axis[2]), .0888))
    records = []
    for param, clipped in ((lo, op('greater', lo, work.constant(-extent))), (hi, op('lt', hi, extent))):
        point = work.along(anchor, param, axis)
        depth = op('offset', op('mul', point[2], side), -half)
        valid = op('mul', eligible, op('le', depth, .5 * margin))
        mid_z = op('add', point[2], op('mul', side, op('scale', op('offset', depth, -.5 * margin), -.5)))
        records.append((valid, clipped, op('offset', depth, .5 * margin), (*point[:2], mid_z)))
    return records, high_first


def emit(cx, geom_xpos, geom_xmat, geom_size, margin=0., multiccd=True, ccd_tolerance=1e-6, ccd_iterations=35):
    """Borrow capsule-first pair tiles [P,G,2,3/9] and static sizes. No DMA.

    Return valid (int32), distance, world position and row-major frame in two
    caller-owned local slots, or one when multiccd is disabled. Pass the
    effective detection margin, not the post-compaction inclusion threshold.
    Lower the caller's combined operation stream with execute_ops.
    """
    work = native._Geometry(cx)
    op = work.op
    ball, extent = map(float, geom_size[0][:2])
    radius, half = map(float, geom_size[1][:2])
    rotation = geom_xmat.rows(1, 1)
    origin = geom_xpos.rows(1, 1)
    offset = op('sub', geom_xpos.rows(0, 1), origin)
    local = work.own(_math.emit_mat_t_vec(cx, rotation, offset))
    pole = work.own(_column(cx, geom_xmat.rows(0, 1), 2))
    axis_tile = work.own(_math.emit_mat_t_vec(cx, rotation, pole))
    axis, center = (tuple(tile.cols(col) for col in range(3)) for tile in (axis_tile, local))
    work.keep(local, axis_tile)
    unit, length, axial, feature, separated = map(work.own, native._gjk(
        cx, center, axis, radius, half, extent, ball + margin, float(ccd_tolerance), int(ccd_iterations)))
    normal = tuple(unit.cols(idx) for idx in range(3))
    deep = op('mul', op('le', length, float(ccd_tolerance)), op('le', separated, 0.))
    side = feature
    primary = op('offset', length, -ball)
    segment = work.along(center, axial, axis)
    point = work.along(segment, op('scale', op('offset', length, ball), -.5), normal)
    cap = work.along(segment, work.constant(-ball - .5 * margin), normal)
    facing = tuple(op('neg', val) for val in normal)
    flags = work.temp(1, 1, nl.int32)
    saved = (local, axis_tile, deep, flags, primary, separated, *cap, *point, *facing, side)
    work.keep(*saved)
    start = len(cx.ops)
    simplex, count = native._gjk(cx, center, axis, radius, half, extent, 0., float(ccd_tolerance), int(ccd_iterations),
                          inflate=(ball, margin))
    witness = tuple(map(work.own, native._epa(cx, center, axis, (radius, half, extent, ball), simplex, count,
                                       margin, float(ccd_tolerance), int(ccd_iterations))))
    _math._release(cx, *simplex, count)
    vec = work.own(_math._join(cx, *witness[:3]))
    direction, penetration = map(work.own, _math.emit_normalize3(cx, vec))
    cx.issue('copy_if', primary, op('offset', op('neg', penetration), margin), deep)
    cx.issue('copy_if', side, witness[6], deep)
    for idx in range(3):
        midpoint = op('sub', witness[3+idx], op('scale', witness[idx], .5))
        cx.issue('copy_if', point[idx], midpoint, deep)
        cx.issue('copy_if', cap[idx], witness[3+idx], deep)
        cx.issue('copy_if', facing[idx], direction.cols(idx), deep)
    body = tuple(cx.ops[start:])
    cx.ops[start:] = [('ccd_if', flags.ref(), deep.ref(), body)]
    work.keep(*saved)
    valid = op('mul', op('lt', primary, float(margin)), op('le', separated, 0.))
    records = [(valid, primary, point, facing)]
    if multiccd:
        axial_delta = op('scale', op('sub', point[2], cap[2]), 2.)
        eligible = op('greater', op('mul', side, axial_delta), work.constant(1e-15))
        (left, right), high_first = _clip(work, center, axis, extent, radius, half, margin, cap, side, eligible)
        any_clip = op('mul', valid, op('ge', op('add', left[0], right[0]), 1.))
        two = op('ge', op('add', op('mul', left[0], op('offset', left[1], 1.)),
                          op('mul', right[0], op('offset', right[1], 1.))), 2.)
        cap_normal = (work.constant(0.), work.constant(0.), op('neg', side))
        records = []
        for index, (first, other) in enumerate(((left, right), (right, left))):
            take_first = op('mul', first[0], work.choose(other[0], op('le', high_first, 0.), 1.))
            distance = work.choose(take_first, first[2], other[2])
            contact = tuple(work.choose(take_first, val, alt) for val, alt in zip(first[3], other[3], strict=True))
            selected_normal = tuple(work.choose(any_clip, val, alt)
                                    for val, alt in zip(cap_normal, facing, strict=True))
            records.append((valid if not index else op('mul', any_clip, two), work.choose(any_clip, distance, primary),
                            tuple(work.choose(any_clip, val, alt) for val, alt in zip(contact, point, strict=True)),
                            selected_normal))
    count = len(records)
    outputs = (cx.temp(count, 1, nl.int32), *(cx.temp(count, width) for width in (1, 3, 9)))
    for slot, (mask, dist, pos, direction) in enumerate(records):
        pos = work.own(_math.emit_mat_vec(cx, rotation, work.own(_math._join(cx, *pos))))
        unit = work.own(_math.emit_mat_vec(cx, rotation, work.own(_math._join(cx, *direction))))
        frame = work.own(_frame(cx, unit))
        cx.issue('copy', outputs[0].rows(slot, 1), mask)
        for target, value in zip(outputs[1:], (dist, op('add', origin, pos), frame), strict=True):
            cx.issue('copy', target.rows(slot, 1), work.choose(mask, value, 0.))
    work.keep()
    return outputs
