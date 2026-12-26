"""Distance links with static endpoints and frame-local world-space twists."""

from operator import index

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('maximal_distance',
                  ('xpos', 'xquat', 'local_anchor', 'velocity', 'omega', 'inv_inertia', 'inv_mass',
                   'target', 'dt', 'target_speed', 'compliance', 'damping', 'valid'),
                  ('arm', 'anchors', 'distance', 'error', 'axis', 'relative_velocity', 'effective_mass',
                   'no_response', 'impulse', 'force', 'torque', 'velocity', 'omega', 'xpos', 'xquat'))


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _dot(cx, left, right):
    products = cx.binary('mul', left, right)
    result = cx.temp(left.shape[0], 1)
    cx.issue('sum_cols', result, products)
    cx.release(products)
    return result


def _repeat(cx, scalar, rows):
    result = cx.temp(rows, 1)
    cx.issue('fill', result, result, 1.)
    cx.issue('mul_rows', result, result, scalar)
    return result


def _geometry(cx, xpos, xquat, local, ends):
    positions = _conv.gather_static(cx, xpos, ends)
    quats = _conv.gather_static(cx, xquat, ends)
    arm = _math.emit_rotate(cx, local, quats)
    anchors = cx.binary('add', positions, arm)
    _math._release(cx, positions, quats)
    return arm, anchors


def _sweep(cx, pairs, iterations, jac, response, twist, bias, softness, inverse, speed):
    impulse = cx.binary('fill', bias, 0.)
    for sweep in range(iterations):
        for row, ends in enumerate(pairs):
            residual = cx.binary('mul', softness.rows(row, 1), impulse.rows(row, 1))
            if not row and not sweep:
                current = cx.binary('copy', speed.rows(row, 1))
            else:
                current, other = (_dot(cx, direction.rows(row, 1), twist.rows(body, 1))
                                  for direction, body in zip(jac, ends, strict=True))
                cx.issue('add', current, current, other)
                cx.release(other)
            cx.issue('add', current, current, bias.rows(row, 1))
            cx.issue('add', residual, current, residual)
            cx.release(current)
            delta = cx.binary('mul', residual, inverse.rows(row, 1))
            cx.release(residual)
            dest = impulse.rows(row, 1)
            cx.issue('sub', dest, dest, delta)
            for end, body in enumerate(ends):
                change = _math._scale(cx, delta, response[end].rows(row, 1))
                dest = twist.rows(body, 1)
                cx.issue('sub', dest, dest, change)
                cx.release(change)
            cx.release(delta)
    return impulse


def _drift(cx, xpos, xquat, velocity, omega, inv_mass, inertia, dt):
    magnitude = cx.binary('abs', inertia)
    mobility = cx.temp(*inv_mass.shape)
    cx.issue('sum_cols', mobility, magnitude)
    cx.issue('add', mobility, mobility, inv_mass)
    moving = _positive(cx, mobility)
    _math._release(cx, magnitude, mobility)
    step = _repeat(cx, dt, xpos.shape[0])
    position = _math.emit_scale_add(cx, xpos, step, velocity)
    axis, speed = emit_normalize3(cx, omega)
    cx.issue('mul', speed, speed, step)
    delta = _math.emit_axis_angle_to_quat(cx, axis, speed)
    product = _math.emit_quat_mul(cx, delta, xquat)
    orientation = _math._normalize_quat(cx, product)
    _math._release(cx, step, axis, speed, delta, product)
    fixed = cx.binary('le', moving, 0.)
    for result, original in ((position, xpos), (orientation, xquat)):
        for col in range(result.shape[1]):
            cx.issue('copy_if', result.cols(col), original.cols(col), fixed)
    _math._release(cx, moving, fixed)
    return position, orientation


def emit(cx, xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, target, dt,
         target_speed, compliance, damping, valid, body_id, iterations):
    """Borrow frame tiles; vectorize geometry across rows, serialize shared-body commits."""
    rows = len(body_id)
    ends = tuple(zip(*body_id, strict=True))
    arms, points = zip(*(_geometry(cx, xpos, xquat, local_anchor.cols(3 * end, 3), bodies)
                         for end, bodies in enumerate(ends)), strict=True)
    anchors = _math._join(cx, *points)
    gap = cx.binary('sub', points[1], points[0])
    _math._release(cx, *points)
    squared = _math.emit_dot3(cx, gap, gap)
    live = _positive(cx, squared)
    safe = cx.select(live, squared, 1.)
    norm_inv = emit_rsqrt(cx, safe)
    distance = cx.binary('mul', squared, norm_inv)
    axis = _math._scale(cx, norm_inv, gap)
    _math._release(cx, squared, safe, norm_inv, gap)
    error = cx.binary('sub', distance, target)
    arm = _math._join(cx, *arms)
    twist = _math._join(cx, velocity, omega)
    jac, response = [], []
    speed = cx.binary('fill', target, 0.)
    diagonal = cx.binary('fill', target, 0.)
    negative = cx.binary('neg', axis)
    for bodies, offset, linear in zip(ends, arms, (negative, axis), strict=True):
        angular = _math.emit_cross(cx, offset, linear)
        jac.append(_math._join(cx, linear, angular))
        mass = _conv.gather_static(cx, inv_mass, bodies)
        inertia = _conv.gather_static(cx, inv_inertia, bodies)
        translation = _math._scale(cx, mass, linear)
        rotation = _math.emit_mat_vec(cx, inertia, angular)
        response.append(_math._join(cx, translation, rotation))
        initial = _conv.gather_static(cx, twist, bodies)
        for total, vector in ((speed, initial), (diagonal, response[-1])):
            part = _dot(cx, jac[-1], vector)
            cx.issue('add', total, total, part)
            cx.release(part)
        _math._release(cx, offset, angular, mass, inertia, translation, rotation, initial)
    cx.release(negative)
    responsive = _positive(cx, diagonal)
    cx.issue('mul', live, live, responsive)
    active = cx.select(valid, live, 0.)
    _math._release(cx, responsive, live)
    inactive = cx.binary('le', active, 0.)
    no_response = cx.temp(rows, 1, nl.int32)
    cx.issue('copy', no_response, inactive)
    effective = emit_recip_or(cx, diagonal, active, 0.)
    step = _repeat(cx, dt, rows)
    scale = cx.binary('mul', compliance, damping)
    cx.issue('add', scale, scale, step)
    inv_scale = emit_recip(cx, scale)
    bias = cx.binary('mul', error, inv_scale)
    cx.issue('sub', bias, bias, target_speed)
    cx.issue('mul', scale, step, scale)
    softness = emit_recip(cx, scale)
    cx.issue('mul', softness, softness, compliance)
    cx.issue('add', diagonal, diagonal, softness)
    inverse = emit_recip_or(cx, diagonal, active, 0.)
    _math._release(cx, inv_scale, scale, diagonal)
    impulse = _sweep(cx, body_id, iterations, jac, response, twist, bias, softness, inverse, speed)
    _math._release(cx, *response, bias, softness, inverse)
    rate = emit_recip(cx, step)
    cx.issue('mul', rate, rate, impulse)
    wrench = [_math._scale(cx, rate, direction) for direction in jac]
    zero = cx.binary('fill', rate, 0.)
    for value in wrench:
        for col in range(6):
            cx.issue('copy_if', value.cols(col), zero, inactive)
    force = _math._join(cx, *(value.cols(0, 3) for value in wrench))
    torque = _math._join(cx, *(value.cols(3, 3) for value in wrench))
    _math._release(cx, *jac, *wrench, zero, inactive, active, rate, step)
    updated = []
    for start, original in ((0, velocity), (3, omega)):
        result = cx.binary('copy', twist.cols(start, 3))
        diff = cx.binary('sub', result, original)
        cx.issue('abs', diff, diff)
        same = cx.binary('le', diff, 0.)
        cx.issue('copy_if', result, original, same)
        updated.append(result)
        _math._release(cx, diff, same)
    cx.release(twist)
    pose = _drift(cx, xpos, xquat, *updated, inv_mass, inv_inertia, dt)
    return arm, anchors, distance, error, axis, speed, effective, no_response, impulse, force, torque, *updated, *pose


def build(m=None, G=1, *, body_id=None, nbody=None, iterations=None):
    """Specialize the graph and sweep count, never the active subset or target."""
    if body_id is None:
        body_id = m.body_id
    pairs = tuple(tuple(map(index, pair)) for pair in body_id)
    if not pairs or any(len(pair) != 2 or pair[0] == pair[1] for pair in pairs):
        raise ValueError('expected nonempty rows of distinct endpoints')
    if nbody is None:
        nbody = m.nbody if m is not None else max(map(max, pairs)) + 1
    if iterations is None:
        iterations = getattr(m, 'iterations', 1)
    nbody, iterations = index(nbody), index(iterations)
    if iterations < 0 or any(not 0 <= body < nbody for pair in pairs for body in pair):
        raise ValueError('expected nonnegative iterations and in-range bodies')
    if m is not None:
        return m.cache((__name__, G, pairs, nbody, iterations),
                       lambda: build(G=G, body_id=pairs, nbody=nbody, iterations=iterations))
    cx = _conv.Context(G)
    rows = len(pairs)
    sizes = ((nbody, 3), (nbody, 4), (rows, 6), (nbody, 3), (nbody, 3), (nbody, 9), (nbody, 1),
             (rows, 1), (1, 1), (rows, 1), (rows, 1), (rows, 1))
    inputs = (*(cx.temp(*size) for size in sizes), cx.temp(rows, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, pairs, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, target, dt,
               target_speed, compliance, damping, valid):
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        sources = (xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, target, dt,
                   target_speed, compliance, damping, valid)
        for num, source in enumerate(sources):
            nisa.dma_copy(dst=slots[num], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for num in outputs:
            out = nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[num])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * len(sizes) + (np.int32,))
