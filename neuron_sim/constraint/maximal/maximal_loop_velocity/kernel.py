"""Frozen-pose point constraints with sequential shared-body velocity commits."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('maximal_loop_velocity',
                  ('xquat', 'velocity', 'omega', 'inv_mass', 'inv_inertia', 'local_anchor', 'valid'),
                  ('velocity', 'omega', 'impulse', 'residual'))


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def _assemble(cx, xquat, inv_mass, inv_inertia, local_anchor, valid, ends):
    rotation = _math.emit_quat_to_mat(cx, xquat)
    transpose = _math.emit_mat_t(cx, rotation)
    product = _math.emit_mat_mat(cx, rotation, inv_inertia)
    world = _math.emit_mat_mat(cx, product, transpose)
    for tile in (rotation, transpose, product):
        cx.release(tile)

    rows = len(ends)
    diagonal = cx.temp(rows, 3)
    sides = []
    for side in range(2):
        indices = tuple(pair[side] for pair in ends)
        quat = _conv.gather_static(cx, xquat, indices)
        arm = _math.emit_rotate(cx, local_anchor.cols(3 * side, 3), quat)
        cx.release(quat)
        for axis in range(3):
            masked = cx.select(valid, arm.cols(axis), 0.)
            cx.issue('copy', arm.cols(axis), masked)
            cx.release(masked)
        inertia = _conv.gather_static(cx, world, indices)
        mass = _conv.gather_static(cx, inv_mass, indices)
        axes = []
        for axis in range(3):
            head, tail = (axis + 1) % 3, (axis + 2) % 3
            jac = cx.temp(rows, 3)
            cx.issue('fill', jac.cols(axis), jac.cols(axis), 0.)
            cx.issue('copy', jac.cols(head), arm.cols(tail))
            cx.issue('neg', jac.cols(tail), arm.cols(head))
            response = _math.emit_mat_vec(cx, inertia, jac)
            angular = _math.emit_dot3(cx, jac, response)
            cx.issue('add', angular, mass, angular)
            target = diagonal.cols(axis)
            if side == 0:
                cx.issue('copy', target, angular)
            else:
                cx.issue('add', target, target, angular)
            cx.release(angular)
            axes.append((jac, response))
        sides.append(axes)
        for tile in (mass, inertia, arm):
            cx.release(tile)
    cx.release(world)
    zero = cx.binary('fill', diagonal, 0.)
    positive = cx.binary('greater', diagonal, zero)
    cx.release(zero)
    inverse = emit_recip_or(cx, diagonal, positive, 0., seed=_vector_recip, steps=0)
    cx.release(positive)
    cx.release(diagonal)
    for axis in range(3):
        masked = cx.select(valid, inverse.cols(axis), 0.)
        cx.issue('copy', inverse.cols(axis), masked)
        cx.release(masked)
    return sides, inverse


def _speed(cx, velocity, omega, sides, link, pair, axis):
    speeds = []
    for side, body in enumerate(pair):
        jac = sides[side][axis][0].rows(link, 1)
        speed = _math.emit_dot3(cx, jac, omega.rows(body, 1))
        cx.issue('add', speed, speed, velocity.rows(body, 1).cols(axis))
        speeds.append(speed)
    cx.issue('sub', speeds[1], speeds[1], speeds[0])
    cx.release(speeds[0])
    return speeds[1]


def _commit(cx, state, response, delta, op):
    change = cx.temp(*state.shape)
    for col in range(state.shape[1]):
        cx.issue('mul', change.cols(col), response.cols(col), delta)
    changed = cx.binary('abs', change)
    cx.issue(op, change, state, change)
    cx.issue('copy_if', state, change, changed)
    cx.release(changed)
    cx.release(change)


def emit(cx, xquat, velocity, omega, inv_mass, inv_inertia, local_anchor, valid, ends, iterations):
    """Borrow inputs; return new velocity, omega, impulse and exit residual tiles."""
    linear = cx.binary('copy', velocity)
    angular = cx.binary('copy', omega)
    sides, inverse = _assemble(cx, xquat, inv_mass, inv_inertia, local_anchor, valid, ends)
    impulse = cx.binary('fill', inverse, 0.)
    for _ in range(iterations):
        for link, pair in enumerate(ends):
            for axis in range(3):
                speed = _speed(cx, linear, angular, sides, link, pair, axis)
                weight = inverse.rows(link, 1).cols(axis)
                cx.issue('neg', speed, speed)
                cx.issue('mul', speed, speed, weight)
                delta = cx.select(weight, speed, 0.)
                cx.release(speed)
                total = impulse.rows(link, 1).cols(axis)
                cx.issue('add', total, total, delta)
                for side, body in enumerate(pair):
                    op = 'sub' if side == 0 else 'add'
                    response = sides[side][axis][1].rows(link, 1)
                    _commit(cx, linear.rows(body, 1).cols(axis), inv_mass.rows(body, 1), delta, op)
                    _commit(cx, angular.rows(body, 1), response, delta, op)
                cx.release(delta)
    cx.release(inverse)
    residual = cx.binary('fill', impulse, 0.)
    for link, pair in enumerate(ends):
        for axis in range(3):
            speed = _speed(cx, linear, angular, sides, link, pair, axis)
            cx.issue('copy_if', residual.rows(link, 1).cols(axis), speed, valid.rows(link, 1))
            cx.release(speed)
    for axes in sides:
        for jac, response in axes:
            cx.release(jac)
            cx.release(response)
    return linear, angular, impulse, residual


def build(m=None, G=1, *, nbody, body_id, iterations):
    """Specialize the graph and sweep count, never the pose or mass properties."""
    indices = np.asarray(body_id)
    if indices.ndim != 2 or indices.shape[1] != 2 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError('expected two integer indices per link')
    ends = tuple(map(tuple, indices.tolist()))
    if any(left == right or not (0 <= left < nbody and 0 <= right < nbody) for left, right in ends):
        raise ValueError('expected distinct in-range endpoints')
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if m is not None:
        return m.cache((__name__, G, nbody, ends, iterations),
                       lambda: build(G=G, nbody=nbody, body_id=indices, iterations=iterations))
    cx = _conv.Context(G)
    interface = BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions
    if not ends:
        @nki.jit
        def identity(velocity, omega):
            results = []
            for source in (velocity, omega):
                tile = nl.ndarray(source.shape, nl.float32, buffer=nl.sbuf)
                out = nl.ndarray(source.shape, nl.float32, buffer=nl.shared_hbm)
                nisa.dma_copy(dst=tile, src=source)
                nisa.dma_copy(dst=out, src=tile)
                results.append(out)
            return tuple(results)

        cx.temp(nbody, 3)
        cx.temp(nbody, 3)
        cx.instructions['DMA'] = 4
        return _conv.Kernel(*interface, cx.slot_bytes, identity, tuple(cx.shapes), input_names=('velocity', 'omega'),
                            output_names=('velocity', 'omega'))

    inputs = (cx.temp(nbody, 4), cx.temp(nbody, 3), cx.temp(nbody, 3), cx.temp(nbody, 1),
              cx.temp(nbody, 9), cx.temp(len(ends), 6), cx.temp(len(ends), 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, ends, iterations))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(xquat, velocity, omega, inv_mass, inv_inertia, local_anchor, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((xquat, velocity, omega, inv_mass, inv_inertia, local_anchor, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(*interface, cx.slot_bytes, kernel, shapes[:len(inputs)], (np.float32,) * 6 + (np.int32,))
