"""Single sphere–cylinder contact on resident float32 pair tiles; no slot assembly."""

from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _column, _frame, _unit
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt


def _copy_vector_if(cx, target, source, mask):
    for col in range(3):
        cx.issue('copy_if', target.cols(col), source.cols(col), mask)


def emit_contacts(cx, geom_xpos, geom_xmat, geom_size, margin=0, gap=0):
    """Borrow [P,G,2,3/9] pair views (sphere first), static sizes and pair options.

    Return owned [P,G,1,1/1/3/9] valid (0/1), dist, pos and row-major frame.
    Only valid lanes describe contacts. Inputs and outputs remain in SBUF.
    """
    sphere, cylinder = geom_xpos.rows(0, 1), geom_xpos.rows(1, 1)
    axis = _column(cx, geom_xmat.rows(1, 1), 2)
    ball = float(geom_size[0][0])
    radius, half = map(float, geom_size[1][:2])
    bound = float(margin) + float(gap) + ball

    offset = cx.binary('sub', sphere, cylinder)
    axial = _math.emit_dot3(cx, offset, axis)
    projection = _math._scale(cx, axial, axis)
    radial = cx.binary('sub', offset, projection)
    cx.release(projection)
    radial_sq = _math.emit_dot3(cx, radial, radial)
    nonzero = cx.binary('ge', radial_sq, 2.**-149)
    safe_sq = cx.select(nonzero, radial_sq, 1.)
    inverse = emit_rsqrt(cx, safe_sq)
    radial_unit = _math._scale(cx, inverse, radial)
    radial_len = cx.binary('mul', radial_sq, inverse)
    _math._release(cx, nonzero, safe_sq, inverse)
    cap = cx.binary('lt', radial_sq, radius * radius)
    abs_axial = cx.binary('abs', axial)
    side = cx.binary('lt', abs_axial, half)
    axial_excess = cx.binary('offset', abs_axial, -half)
    radial_excess = cx.binary('offset', radial_len, -radius)
    prefer_cap = cx.binary('greater', axial_excess, radial_excess)
    cx.issue('mul', prefer_cap, prefer_cap, cap)
    zero = cx.binary('fill', axial, 0.)
    cx.issue('copy_if', side, zero, prefer_cap)
    cx.issue('copy_if', cap, zero, side)
    _math._release(cx, radial_sq, abs_axial, axial_excess, prefer_cap, zero, radial_len)

    nonpositive = cx.binary('le', axial, 0.)
    sign = cx.binary('scale', nonpositive, -2.)
    cx.issue('offset', sign, sign, 1.)
    facing = _math._scale(cx, sign, axis)
    end = cx.binary('scale', sign, half)
    cx.issue('sub', end, end, axial)
    delta = _math._scale(cx, end, axis)
    inward = _math._scale(cx, radial_excess, radial_unit)
    cx.issue('sub', delta, delta, inward)
    cx.issue('neg', radial, radial)
    _copy_vector_if(cx, delta, radial, side)
    _math._release(cx, nonpositive, sign, end, axial, radial, radial_unit, radial_excess, inward)

    squared = _math.emit_dot3(cx, delta, delta)
    normal, length = emit_normalize3(cx, delta)
    tiny = cx.binary('lt', length, 1e-15)
    sphere_axis = _column(cx, geom_xmat.rows(0, 1), 2)
    cross = _math.emit_cross(cx, sphere_axis, axis)
    fallback = _unit(cx, cross)
    _copy_vector_if(cx, normal, fallback, tiny)
    _math._release(cx, delta, sphere_axis, axis, cross, fallback, tiny)

    valid = cx.binary('le', squared, bound ** 2)
    side_valid = cx.binary('le', squared, (bound + radius) ** 2)
    cx.issue('copy_if', valid, side_valid, side)
    dist = cx.binary('offset', length, -ball)
    side_dist = cx.binary('offset', dist, -radius)
    cx.issue('copy_if', dist, side_dist, side)
    _math._release(cx, squared, side_valid, length, side, side_dist)

    plane_delta = cx.binary('scale', facing, -half)
    cx.issue('add', plane_delta, offset, plane_delta)
    depth = _math.emit_dot3(cx, plane_delta, facing)
    cap_valid = cx.binary('le', depth, bound)
    cx.issue('copy_if', valid, cap_valid, cap)
    cx.issue('offset', depth, depth, -ball)
    cx.issue('copy_if', dist, depth, cap)
    cx.issue('neg', facing, facing)
    _copy_vector_if(cx, normal, facing, cap)
    _math._release(cx, plane_delta, offset, facing, cap_valid, cap, depth)

    shift = cx.binary('scale', dist, 0.5)
    cx.issue('offset', shift, shift, ball)
    pos = _math.emit_scale_add(cx, sphere, shift, normal)
    frame = _frame(cx, normal)
    _math._release(cx, shift, normal)
    return valid, dist, pos, frame
