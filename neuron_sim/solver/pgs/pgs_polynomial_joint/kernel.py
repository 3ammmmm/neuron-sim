"""Runtime polynomial joint rows and ordered bilateral impulse sweeps."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.pgs.pgs_scalar import _vector_recip
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('pgs_polynomial_joint',
                  ('qpos', 'qvel', 'inv_mass', 'polycoef', 'efc_active', 'warmstart', 'beta', 'dt'),
                  ('efc_pos', 'derivative', 'efc_J', 'efc_vel', 'target', 'diagonal', 'responding',
                   'impulse', 'qvel', 'residual'))


def _coordinates(cx, qpos, indices):
    result = cx.temp(len(indices), 1)
    for row, joint in enumerate(indices):
        dest = result.rows(row, 1)
        if joint < 0:
            cx.issue('fill', dest, dest, 0.)
        else:
            cx.issue('copy', dest, qpos.cols(joint))
    return result


def _polynomial(cx, argument, coef):
    value = cx.binary('copy', coef.cols(4))
    slope = cx.binary('fill', value, 0.)
    for degree in range(3, -1, -1):
        cx.issue('mul', slope, slope, argument)
        cx.issue('add', slope, slope, value)
        cx.issue('mul', value, value, argument)
        cx.issue('add', value, value, coef.cols(degree))
    return value, slope


def _dot(cx, jac, velocity):
    products = cx.binary('mul_rows', jac, velocity)
    result = cx.temp(jac.shape[0], 1)
    cx.issue('sum_cols', result, products)
    cx.release(products)
    return result


def _commit(cx, velocity, response, change, joints):
    for joint in joints:
        increment = cx.binary('mul', response.cols(joint), change)
        dest = velocity.cols(joint)
        cx.issue('add', dest, dest, increment)
        cx.release(increment)


def emit(cx, qpos, qvel, inv_mass, polycoef, efc_active, warmstart, beta, dt, joint_id, iterations):
    """Borrow resident inputs; each row sees the preceding row's committed speed."""
    rows = len(joint_id)
    first, second = zip(*joint_id, strict=True)
    argument = _coordinates(cx, qpos, second)
    value, slope = _polynomial(cx, argument, polycoef)
    cx.release(argument)
    position = _coordinates(cx, qpos, first)
    cx.issue('sub', position, position, value)
    cx.release(value)
    error = cx.select(efc_active, position, 0.)
    cx.release(position)
    derivative = cx.select(efc_active, slope, 0.)
    cx.release(slope)
    jac = cx.temp(rows, qvel.shape[1])
    cx.issue('fill', jac, jac, 0.)
    one = cx.binary('fill', beta, 1.)
    for row, (left, right) in enumerate(joint_id):
        entries = jac.rows(row, 1)
        if left >= 0:
            cx.issue('copy_if', entries.cols(left), one, efc_active.rows(row, 1))
        if right >= 0:
            dest = entries.cols(right)
            cx.issue('sub', dest, dest, derivative.rows(row, 1))
    cx.release(one)
    speed = _dot(cx, jac, qvel)
    target = cx.binary('mul_rows', error, beta)
    cx.issue('neg', target, target)
    inverse_dt = emit_recip(cx, dt, seed=_vector_recip, steps=0)
    cx.issue('mul_rows', target, target, inverse_dt)
    cx.release(inverse_dt)
    response = cx.binary('mul_rows', jac, inv_mass)
    products = cx.binary('mul', jac, response)
    diagonal = cx.temp(rows, 1)
    cx.issue('sum_cols', diagonal, products)
    cx.release(products)
    zero = cx.binary('fill', diagonal, 0.)
    live = cx.binary('greater', diagonal, zero)
    cx.release(zero)
    responding = cx.temp(rows, 1, nl.int32)
    cx.issue('copy', responding, live)
    impulse = cx.select(live, warmstart, 0.)
    joints = [tuple(dict.fromkeys(index for index in pair if index >= 0)) for pair in joint_id]
    velocity = cx.binary('fill', qvel, 0.)
    for row, indices in enumerate(joints):
        _commit(cx, velocity, response.rows(row, 1), impulse.rows(row, 1), indices)
    cx.issue('add', velocity, qvel, velocity)
    if iterations:
        inverse = emit_recip_or(cx, diagonal, live, 0., seed=_vector_recip, steps=0)
        for _ in range(iterations):
            for row, indices in enumerate(joints):
                delta = _dot(cx, jac.rows(row, 1), velocity)
                cx.issue('sub', delta, target.rows(row, 1), delta)
                cx.issue('mul', delta, delta, inverse.rows(row, 1))
                old = impulse.rows(row, 1)
                cx.issue('add', delta, old, delta)
                new = cx.select(live.rows(row, 1), delta, 0.)
                cx.issue('sub', delta, new, old)
                cx.issue('copy', old, new)
                cx.release(new)
                _commit(cx, velocity, response.rows(row, 1), delta, indices)
                cx.release(delta)
        cx.release(inverse)
    cx.release(live)
    cx.release(response)
    residual = _dot(cx, jac, velocity)
    cx.issue('sub', residual, residual, target)
    return error, derivative, jac, speed, target, diagonal, responding, impulse, velocity, residual


def build(m=None, G=1, *, njoint, joint_id, iterations):
    """Specialize topology and sweep count; beta and dt are scalar ports per environment."""
    pairs = np.asarray(joint_id)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError('expected two integer joint indices per row')
    topology = tuple(tuple(map(int, pair)) for pair in pairs)
    if njoint < 1 or any(not -1 <= index < njoint for pair in topology for index in pair):
        raise ValueError('joint index out of range')
    if type(iterations) is not int or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if m is not None:
        return m.cache((__name__, G, njoint, topology, iterations),
                       lambda: build(G=G, njoint=njoint, joint_id=pairs, iterations=iterations))
    cx = _conv.Context(G)
    interface = BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions
    rows = len(topology)
    if not rows:
        cx.temp(1, njoint)
        shape = cx.shapes[0]
        cx.instructions['DMA'] = 2

        @nki.jit
        def empty(qvel):
            tile = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
            out = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=tile, src=qvel)
            nisa.dma_copy(dst=out, src=tile)
            return out

        return _conv.Kernel(*interface, cx.peak, empty, (shape,), input_names=('qvel',), output_names=('qvel',))

    inputs = (*(cx.temp(1, njoint) for _ in range(3)), cx.temp(rows, 5), cx.temp(rows, 1, nl.int32),
              cx.temp(rows, 1), cx.temp(1, 1), cx.temp(1, 1))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, topology, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(qpos, qvel, inv_mass, polycoef, efc_active, warmstart, beta, dt):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((qpos, qvel, inv_mass, polycoef, efc_active, warmstart, beta, dt)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(*interface, cx.peak, kernel, shapes[:len(inputs)],
                        (np.float32,) * 4 + (np.int32,) + (np.float32,) * 3)
