"""Build-time emitters for resident float32 [128,G,objects,components] tiles.

All arguments are borrowed (including slices); each result is a new whole
slot owned by the caller. Object and G axes are never reduced. Components
are contiguous: scalars 1, vectors 3, wxyz quaternions 4, angular/linear
motions and forces 6, compact inertia 10, row-major matrices 9 or 36.
Products use component-sized accumulators, compositions use vector-sized
intermediates, and trig/normalization own their internal scratch. No DMA.

Per-object component widths (argument order -> result):
cross 3,3->3; dot3 3,3->1; scale_add 3,1,3->3; mat_[t_]vec 9,3->3;
mat_mat 9,9->9; mat_t 9->9. quat_mul 4,4->4; quat_inv 4->4; rotate
3,4->3; quat_to_mat 4->9; quat_mul_axis 4,3->4; quat_sub 4,4->3;
axis_angle_to_quat 3,1->4; quat_integrate 4,3,1->4. inert_mul 10,6->6;
motion_cross[_force] 6,6->6; transform_motion 6,3,9->6.
"""

from math import pi, tau

from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2, emit_sincos
from neuron_sim.primitives.support.static import body_dof_mask


def _release(cx, *tiles):
    for tile in tiles:
        cx.release(tile)


def _join(cx, *parts):
    result = cx.temp(parts[0].shape[0], sum(part.shape[1] for part in parts))
    offset = 0
    for part in parts:
        width = part.shape[1]
        cx.issue('copy', result.cols(offset, width), part)
        offset += width
    return result


def _scale(cx, scalar, vector):
    result = cx.temp(*vector.shape)
    for col in range(vector.shape[1]):
        cx.issue('mul', result.cols(col), scalar, vector.cols(col))
    return result


def _products(cx, target, pairs):
    for index, (left, right) in enumerate(pairs):
        if index == 0:
            cx.issue('mul', target, left, right)
        else:
            term = cx.binary('mul', left, right)
            cx.issue('add', target, target, term)
            cx.release(term)


def emit_dot3(cx, left, right):
    result = cx.temp(left.shape[0], 1)
    _products(cx, result, ((left.cols(col), right.cols(col)) for col in range(3)))
    return result


def emit_cross(cx, left, right):
    result = cx.temp(left.shape[0], 3)
    for col in range(3):
        head, tail = (col + 1) % 3, (col + 2) % 3
        target = result.cols(col)
        cx.issue('mul', target, left.cols(head), right.cols(tail))
        term = cx.binary('mul', left.cols(tail), right.cols(head))
        cx.issue('sub', target, target, term)
        cx.release(term)
    return result


def emit_scale_add(cx, base, scalar, direction):
    result = _scale(cx, scalar, direction)
    cx.issue('add', result, base, result)
    return result


def _matrix_product(cx, left, right, columns, transpose):
    result = cx.temp(left.shape[0], 3 * columns)
    for row in range(3):
        for col in range(columns):
            _products(cx, result.cols(row * columns + col), (
                (left.cols(inner * 3 + row if transpose else row * 3 + inner),
                 right.cols(inner * columns + col)) for inner in range(3)))
    return result


def emit_mat_vec(cx, matrix, vector):
    return _matrix_product(cx, matrix, vector, 1, False)


def emit_mat_t_vec(cx, matrix, vector):
    return _matrix_product(cx, matrix, vector, 1, True)


def emit_mat_mat(cx, left, right):
    return _matrix_product(cx, left, right, 3, False)


def emit_mat_t(cx, matrix):
    return _join(cx, *(matrix.cols(col * 3 + row) for row in range(3) for col in range(3)))


def emit_quat_inv(cx, quat):
    result = cx.binary('copy', quat)
    cx.issue('neg', result.cols(1, 3), quat.cols(1, 3))
    return result


def emit_quat_mul_axis(cx, quat, axis):
    imag = quat.cols(1, 3)
    dot = emit_dot3(cx, imag, axis)
    cx.issue('neg', dot, dot)
    cross = emit_cross(cx, imag, axis)
    vector = emit_scale_add(cx, cross, quat.cols(0), axis)
    result = _join(cx, dot, vector)
    _release(cx, cross, dot, vector)
    return result


def emit_quat_mul(cx, left, right):
    pure = emit_quat_mul_axis(cx, left, right.cols(1, 3))
    result = emit_scale_add(cx, pure, right.cols(0), left)
    cx.release(pure)
    return result


def emit_rotate(cx, vector, quat):
    imag = quat.cols(1, 3)
    cross = emit_cross(cx, imag, vector)
    mixed = emit_scale_add(cx, cross, quat.cols(0), vector)
    result = emit_cross(cx, imag, mixed)
    cx.issue('scale', result, result, 2.)
    cx.issue('add', result, vector, result)
    _release(cx, cross, mixed)
    return result


def emit_quat_to_mat(cx, quat):
    result = cx.temp(quat.shape[0], 9)
    squares = cx.binary('mul', quat, quat)
    for axis in range(3):
        head, tail = (axis + 1) % 3, (axis + 2) % 3
        diag = result.cols(4 * axis)
        cx.issue('add', diag, squares.cols(0), squares.cols(1 + axis))
        for other in (head, tail):
            cx.issue('sub', diag, diag, squares.cols(1 + other))
        symmetric = cx.binary('mul', quat.cols(head + 1), quat.cols(tail + 1))
        skew = cx.binary('mul', quat.cols(0), quat.cols(axis + 1))
        for row, col, op in ((head, tail, 'sub'), (tail, head, 'add')):
            target = result.cols(3 * row + col)
            cx.issue(op, target, symmetric, skew)
            cx.issue('scale', target, target, 2.)
        _release(cx, symmetric, skew)
    cx.release(squares)
    return result


def emit_quat_sub(cx, left, right):
    inverse = emit_quat_inv(cx, right)
    relative = emit_quat_mul(cx, inverse, left)
    cx.release(inverse)
    axis, length = emit_normalize3(cx, relative.cols(1, 3))
    angle = emit_atan2(cx, length, relative.cols(0))
    _release(cx, relative, length)
    cx.issue('scale', angle, angle, 2.)
    limit = cx.binary('fill', angle, pi)
    above = cx.binary('greater', angle, limit)
    wrapped = cx.binary('offset', angle, -tau)
    cx.issue('copy_if', angle, wrapped, above)
    result = _scale(cx, angle, axis)
    _release(cx, angle, axis, limit, above, wrapped)
    return result


def emit_axis_angle_to_quat(cx, axis, angle):
    half = cx.binary('scale', angle, .5)
    sine, cosine = emit_sincos(cx, half)
    vector = _scale(cx, sine, axis)
    result = _join(cx, cosine, vector)
    _release(cx, half, sine, cosine, vector)
    return result


def _normalize_quat(cx, quat):
    total = cx.temp(quat.shape[0], 1)
    _products(cx, total, ((quat.cols(col), quat.cols(col)) for col in range(4)))
    tiny = cx.binary('lt', total, float.fromhex('0x1.4484bep-100'))
    fallback = cx.binary('fill', total, 1.)
    cx.issue('copy_if', total, fallback, tiny)
    inverse = emit_rsqrt(cx, total)
    result = _scale(cx, inverse, quat)
    for col in range(4):
        cx.issue('fill', fallback, fallback, float(col == 0))
        cx.issue('copy_if', result.cols(col), fallback, tiny)
    _release(cx, total, tiny, fallback, inverse)
    return result


def emit_quat_integrate(cx, quat, velocity, dt):
    axis, speed = emit_normalize3(cx, velocity)
    angle = cx.binary('mul', dt, speed)
    delta = emit_axis_angle_to_quat(cx, axis, angle)
    _release(cx, axis, speed, angle)
    unit = _normalize_quat(cx, quat)
    result = emit_quat_mul(cx, unit, delta)
    _release(cx, unit, delta)
    return result


def _split(spatial):
    return spatial.cols(0, 3), spatial.cols(3, 3)


def _spatial_cross(cx, left, right, dual):
    angular, linear = _split(left)
    other, tail = _split(right)
    top = emit_cross(cx, angular, other)
    bottom = emit_cross(cx, angular, tail)
    extra = emit_cross(cx, linear, tail if dual else other)
    target = top if dual else bottom
    cx.issue('add', target, target, extra)
    result = _join(cx, top, bottom)
    _release(cx, top, bottom, extra)
    return result


def emit_motion_cross(cx, left, right):
    return _spatial_cross(cx, left, right, False)


def emit_motion_cross_force(cx, motion, force):
    return _spatial_cross(cx, motion, force, True)


def emit_transform_motion(cx, motion, offset, rotmat):
    angular, linear = _split(motion)
    correction = emit_cross(cx, offset, angular)
    cx.issue('sub', correction, linear, correction)
    top = emit_mat_t_vec(cx, rotmat, angular)
    bottom = emit_mat_t_vec(cx, rotmat, correction)
    result = _join(cx, top, bottom)
    _release(cx, top, bottom, correction)
    return result


def emit_inert_mul(cx, inertia, motion):
    angular, linear = _split(motion)
    matrix = _join(cx, *(inertia.cols(col) for col in (0, 3, 4, 3, 1, 5, 4, 5, 2)))
    top = emit_mat_vec(cx, matrix, angular)
    cx.release(matrix)
    offset = inertia.cols(6, 3)
    moment = emit_cross(cx, offset, linear)
    coupling = emit_cross(cx, offset, angular)
    bottom = _scale(cx, inertia.cols(9), linear)
    cx.issue('add', top, top, moment)
    cx.issue('sub', bottom, bottom, coupling)
    result = _join(cx, top, bottom)
    _release(cx, top, bottom, moment, coupling)
    return result


def emit_mul_m(cx, model, mass, vector):
    """Lower CSR (len(M_colind),1) times (nv,1) -> (nv,1); one product scratch."""
    result = cx.temp(model.nv, 1)
    for row in range(model.nv):
        start = int(model.M_rowadr[row])
        diagonal = start + int(model.M_rownnz[row]) - 1
        cx.issue('mul', result.rows(row, 1), mass.rows(diagonal, 1), vector.rows(row, 1))
        for address in reversed(range(start, diagonal)):
            col = int(model.M_colind[address])
            for dst, src in ((row, col), (col, row)):
                product = cx.binary('mul', mass.rows(address, 1), vector.rows(src, 1))
                target = result.rows(dst, 1)
                cx.issue('add', target, target, product)
                cx.release(product)
    return result


def _point_directions(cx, model, cdof, com, points, bodies):
    mask = body_dof_mask(model)
    for site, body in enumerate(bodies):
        offset = cx.binary('sub', points.rows(site, 1), com.rows(int(model.body_rootid[body]), 1))
        for dof in range(model.nv):
            if mask[body, dof]:
                angular, linear = _split(cdof.rows(dof, 1))
                velocity = emit_cross(cx, angular, offset)
                cx.issue('add', velocity, velocity, linear)
                yield site, dof, velocity, angular
                cx.release(velocity)
        cx.release(offset)


def emit_site_jac(cx, model, cdof, com, points, bodies):
    """(nv,6),(nbody,3),(k,3), static body ids -> [128,G,k,nv,3].

    Context tiles have two free dimensions after G: address (site,dof)
    at row site*nv+dof, or reshape the whole slot without copying.
    """
    result = cx.temp(len(bodies) * model.nv, 3)
    cx.issue('fill', result, result, 0.)
    for site, dof, velocity, _ in _point_directions(cx, model, cdof, com, points, bodies):
        cx.issue('copy', result.rows(site * model.nv + dof, 1), velocity)
    return result


def emit_apply_ft(cx, model, cdof, com, force, torque, points, bodies):
    """Same geometry as site_jac; sum k (force,torque) pairs into (nv,1)."""
    result = cx.temp(model.nv, 1)
    cx.issue('fill', result, result, 0.)
    for site, dof, velocity, angular in _point_directions(cx, model, cdof, com, points, bodies):
        target = result.rows(dof, 1)
        for direction, load in ((velocity, force), (angular, torque)):
            term = emit_dot3(cx, direction, load.rows(site, 1))
            cx.issue('add', target, target, term)
            cx.release(term)
    return result


def _subtract_product(cx, target, left, right):
    product = cx.binary('mul', left, right)
    cx.issue('sub', target, target, product)
    cx.release(product)


def emit_factor6(cx, matrix):
    """36 -> (36,6): lower Cholesky factor and reciprocal diagonals per object."""
    lower = cx.binary('copy', matrix)
    inverse = cx.temp(matrix.shape[0], 6)
    for col in range(6):
        for row in range(col, 6):
            target = lower.cols(6 * row + col)
            for inner in range(col):
                _subtract_product(cx, target, lower.cols(6 * row + inner), lower.cols(6 * col + inner))
            if row == col:
                scale = emit_rsqrt(cx, target)
                cx.issue('copy', inverse.cols(col), scale)
                cx.release(scale)
            else:
                upper = lower.cols(6 * col + row)
                cx.issue('fill', upper, upper, 0.)
            cx.issue('mul', target, target, inverse.cols(col))
    return lower, inverse


def emit_solve6(cx, lower, inverse, rhs):
    """(36,6,6) -> solution (6); forward and backward substitution in result slot."""
    result = cx.binary('copy', rhs)
    for backward in (False, True):
        for row in (reversed(range(6)) if backward else range(6)):
            target = result.cols(row)
            for col in (range(row + 1, 6) if backward else range(row)):
                index = 6 * col + row if backward else 6 * row + col
                _subtract_product(cx, target, lower.cols(index), result.cols(col))
            cx.issue('mul', target, target, inverse.cols(row))
    return result
