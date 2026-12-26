"""Split-velocity point closure on a static maximal-coordinate graph."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.pgs.pgs_scalar import _vector_recip
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding

BINDING = Binding('pgs_loop_drift',
                  ('xpos', 'xquat', 'velocity', 'omega', 'inv_mass', 'inv_inertia', 'local_anchor', 'valid'),
                  ('error', 'impulse', 'pseudo_velocity', 'xpos', 'xquat', 'velocity', 'omega', 'residual'))


def _geometry(cx, position, quat, local, ends):
    arms, points = [], []
    for side, indices in enumerate(ends):
        rotation = _conv.gather_static(cx, quat, indices)
        arm = _math.emit_rotate(cx, local.cols(3 * side, 3), rotation)
        cx.release(rotation)
        point = _conv.gather_static(cx, position, indices)
        cx.issue('add', point, point, arm)
        arms.append(arm)
        points.append(point)
    gap = cx.binary('sub', points[1], points[0])
    _math._release(cx, *points)
    return gap, arms


def _rows(cx, arms, mass, inertia, ends, valid):
    """For each axis store only the axial linear and three angular components."""
    masses = [_conv.gather_static(cx, mass, indices) for indices in ends]
    matrices = [_conv.gather_static(cx, inertia, indices) for indices in ends]
    linear = cx.binary('add', *masses)
    cx.issue('neg', masses[0], masses[0])
    rows = []
    for axis in range(3):
        diagonal = cx.binary('copy', linear)
        angular = []
        head, tail = (axis + 1) % 3, (axis + 2) % 3
        for side, arm in enumerate(arms):
            jac = cx.binary('fill', arm, 0.)
            cx.issue('copy' if side else 'neg', jac.cols(head), arm.cols(tail))
            cx.issue('neg' if side else 'copy', jac.cols(tail), arm.cols(head))
            response = _math.emit_mat_vec(cx, matrices[side], jac)
            term = _math.emit_dot3(cx, jac, response)
            cx.issue('add', diagonal, diagonal, term)
            cx.release(term)
            angular.append((jac, response))
        enabled = cx.select(valid, diagonal, 0.)
        zero = cx.binary('fill', diagonal, 0.)
        live = cx.binary('greater', enabled, zero)
        inverse = emit_recip_or(cx, diagonal, live, 0., seed=_vector_recip, steps=0)
        _math._release(cx, enabled, zero, live, diagonal)
        rows.append((angular, inverse))
    _math._release(cx, linear, *matrices)
    return masses, rows


def _sweep(cx, pseudo, impulse, target, pairs, masses, rows, iterations):
    for _ in range(iterations):
        for link, pair in enumerate(pairs):
            states = [pseudo.rows(body, 1) for body in pair]
            for axis, (angular, inverse) in enumerate(rows):
                speed = cx.binary('sub', states[1].cols(axis), states[0].cols(axis))
                for state, (jac, _) in zip(states, angular, strict=True):
                    term = _math.emit_dot3(cx, jac.rows(link, 1), state.cols(3, 3))
                    cx.issue('add', speed, speed, term)
                    cx.release(term)
                cx.issue('sub', speed, target.rows(link, 1).cols(axis), speed)
                delta = cx.binary('mul', speed, inverse.rows(link, 1))
                cx.release(speed)
                total = impulse.rows(link, 1).cols(axis)
                cx.issue('add', total, total, delta)
                for state, mass, (_, response) in zip(states, masses, angular, strict=True):
                    linear = state.cols(axis)
                    change = cx.binary('mul', delta, mass.rows(link, 1))
                    cx.issue('add', linear, linear, change)
                    cx.release(change)
                    spin = state.cols(3, 3)
                    update = _math._scale(cx, delta, response.rows(link, 1))
                    cx.issue('add', spin, spin, update)
                    cx.release(update)
                cx.release(delta)


def _commit(cx, xpos, xquat, pseudo, dt):
    position = cx.binary('scale', pseudo.cols(0, 3), dt)
    cx.issue('add', position, xpos, position)
    axis, speed = emit_normalize3(cx, pseudo.cols(3, 3))
    angle = cx.binary('scale', speed, dt)
    delta = _math.emit_axis_angle_to_quat(cx, axis, angle)
    product = _math.emit_quat_mul(cx, delta, xquat)
    orientation = _math._normalize_quat(cx, product)
    still = cx.binary('le', speed, 0.)
    for col in range(4):
        cx.issue('copy_if', orientation.cols(col), xquat.cols(col), still)
    _math._release(cx, axis, speed, angle, delta, product, still)
    return position, orientation


def emit(cx, xpos, xquat, velocity, omega, inv_mass, inv_inertia, local_anchor, valid,
         pairs, dt, beta, max_speed, iterations):
    """Borrow runtime tiles, returning physical velocities as read-only aliases."""
    ends = tuple(zip(*pairs, strict=True))
    error, arms = _geometry(cx, xpos, xquat, local_anchor, ends)
    impulse = cx.binary('fill', error, 0.)
    pseudo = cx.temp(xpos.shape[0], 6)
    cx.issue('fill', pseudo, pseudo, 0.)
    if not iterations:
        _math._release(cx, *arms)
        return error, impulse, pseudo, xpos, xquat, velocity, omega, error

    target = cx.binary('scale', error, -beta / dt)
    for lower, bound in ((True, -max_speed), (False, max_speed)):
        limit = cx.binary('fill', target, bound)
        outside = cx.binary('greater', limit, target) if lower else cx.binary('greater', target, limit)
        cx.issue('copy_if', target, limit, outside)
        _math._release(cx, limit, outside)
    rotation = _math.emit_quat_to_mat(cx, xquat)
    transpose = _math.emit_mat_t(cx, rotation)
    left = _math.emit_mat_mat(cx, rotation, inv_inertia)
    world = _math.emit_mat_mat(cx, left, transpose)
    _math._release(cx, rotation, left, transpose)
    masses, rows = _rows(cx, arms, inv_mass, world, ends, valid)
    _math._release(cx, world, *arms)
    _sweep(cx, pseudo, impulse, target, pairs, masses, rows, iterations)
    _math._release(cx, target, *masses)
    for angular, inverse in rows:
        cx.release(inverse)
        for jac, response in angular:
            _math._release(cx, jac, response)
    position, orientation = _commit(cx, xpos, xquat, pseudo, dt)
    residual, arms = _geometry(cx, position, orientation, local_anchor, ends)
    _math._release(cx, *arms)
    return error, impulse, pseudo, position, orientation, velocity, omega, residual


def build(m=None, G=1, *, nbody, body_id, dt, beta, max_speed, iterations):
    """Specialize topology and solver settings; anchors and enable bits stay dynamic."""
    indices = np.asarray(body_id)
    if (indices.ndim != 2 or indices.shape[1] != 2 or not len(indices)
            or not np.issubdtype(indices.dtype, np.integer)
            or any(not (0 <= first < nbody and 0 <= second < nbody) or first == second
                   for first, second in indices)):
        raise ValueError('expected nonempty pairs of distinct in-range body indices')
    if type(iterations) is not int or iterations < 0 or dt <= 0 or beta < 0 or max_speed < 0:
        raise ValueError('invalid drift settings')
    pairs = tuple(map(tuple, indices.tolist()))
    dt, beta, max_speed = map(float, map(np.float32, (dt, beta, max_speed)))
    if m is not None:
        key = (__name__, G, nbody, pairs, dt, beta, max_speed, iterations)
        return m.cache(key, lambda: build(G=G, nbody=nbody, body_id=pairs, dt=dt, beta=beta,
                                         max_speed=max_speed, iterations=iterations))
    cx = _conv.Context(G)
    inputs = (*(cx.temp(nbody, width) for width in (3, 4, 3, 3, 1, 9)),
              cx.temp(len(pairs), 6), cx.temp(len(pairs), 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, pairs, dt, beta, max_speed, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, velocity, omega, inv_mass, inv_inertia, local_anchor, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((xpos, xquat, velocity, omega, inv_mass, inv_inertia, local_anchor, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 7 + (np.int32,))
