"""Fixed-order joint sweeps on resident shared body velocities."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.pgs.pgs_scalar import _vector_recip
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('pgs_joint_rows',
                  ('cvel', 'efc_J', 'response', 'target', 'lower', 'upper', 'efc_active',
                   'initial_impulse', 'initial_valid'),
                  ('impulse', 'cvel', 'residual', 'round_impulse', 'round_delta'))


def _broadcast(cx, op, source, column):
    dest = cx.temp(*source.shape)
    if op == 'joint_mask':
        cx.issue('fill', dest, dest, 0.)
    cx.ops.append((op, dest.ref(), source.ref(), column.ref()))
    cx.instructions['Vector'] += 1
    return dest


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op not in ('joint_mask', 'joint_scale'):
            lower(slots, (instruction,))
            continue
        dst, source, column = (_conv._view(slots, ref) for ref in (dest, left, right))
        if op == 'joint_mask':
            mask = column.view(nl.uint32).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=source, predicate=mask)
        else:
            nisa.tensor_tensor(dst=dst, data1=source, data2=column.broadcast(3, dst.shape[3]),
                               op=nl.multiply, engine=nisa.vector_engine)


def _dot(cx, left, right):
    products = cx.binary('mul' if left.shape == right.shape else 'mul_rows', left, right)
    total = cx.temp(left.shape[0], 1)
    cx.issue('sum_cols', total, products)
    cx.release(products)
    return total


def _project(cx, trial, lower, upper, live):
    for bound, left, right in ((lower, lower, trial), (upper, trial, upper)):
        outside = cx.binary('greater', left, right)
        cx.issue('copy_if', trial, bound, outside)
        cx.release(outside)
    return cx.select(live, trial, 0.)


def _commit(cx, velocity, response, delta):
    change = _broadcast(cx, 'joint_scale', response, delta)
    cx.issue('add', velocity, velocity, change)
    cx.release(change)


def emit(cx, cvel, efc_J, response, target, lower, upper, efc_active, initial_impulse, initial_valid,
         order, iterations):
    """Borrow row-major inputs; return owned tiles, histories flattened in (round, row) order."""
    rows = len(order)
    jac = _broadcast(cx, 'joint_mask', efc_J, efc_active)
    motion = _broadcast(cx, 'joint_mask', response, efc_active)
    diagonal = _dot(cx, jac, motion)
    zero = cx.binary('fill', diagonal, 0.)
    live = cx.binary('greater', diagonal, zero)
    cx.release(zero)
    inverse = emit_recip_or(cx, diagonal, live, 0., seed=_vector_recip, steps=0) if iterations else None
    cx.release(diagonal)

    magnitude = cx.binary('mask_bits', initial_impulse, 0x7fffffff)
    finite = cx.binary('le', magnitude, float(np.finfo(np.float32).max))
    cx.release(magnitude)
    valid = cx.select(initial_valid, finite, 0.)
    cx.release(finite)
    cx.issue('mul', valid, valid, live)
    seed = cx.select(valid, initial_impulse, 0.)
    impulse = _project(cx, seed, lower, upper, valid)
    cx.release(seed)
    cx.release(valid)
    velocity = cx.binary('fill', cvel, 0.)
    for row in range(rows):
        _commit(cx, velocity, motion.rows(row, 1), impulse.rows(row, 1))
    cx.issue('add', velocity, velocity, cvel)

    history = cx.temp(iterations * rows, 1)
    changes = cx.temp(iterations * rows, 1)
    for step in range(iterations):
        for row in order:
            old = impulse.rows(row, 1)
            trial = _dot(cx, jac.rows(row, 1), velocity)
            cx.issue('sub', trial, target.rows(row, 1), trial)
            cx.issue('mul', trial, trial, inverse.rows(row, 1))
            cx.issue('add', trial, old, trial)
            new = _project(cx, trial, lower.rows(row, 1), upper.rows(row, 1), live.rows(row, 1))
            cx.release(trial)
            delta = changes.rows(step * rows + row, 1)
            cx.issue('sub', delta, new, old)
            _commit(cx, velocity, motion.rows(row, 1), delta)
            cx.issue('copy', old, new)
            cx.release(new)
        cx.issue('copy', history.rows(step * rows, rows), impulse)
    if inverse is not None:
        cx.release(inverse)
    cx.release(motion)
    speed = _dot(cx, jac, velocity)
    cx.release(jac)
    cx.issue('sub', speed, speed, target)
    residual = cx.select(live, speed, 0.)
    cx.release(speed)
    cx.release(live)
    return impulse, velocity, residual, history, changes


def build(m=None, G=1, *, nbody=None, order, iterations):
    """Specialize body count, common row permutation and round budget only."""
    if nbody is None and m is not None:
        nbody = m.nbody
    order = tuple(order)
    rows = len(order)
    if not all(type(row) is int or isinstance(row, np.integer) for row in order) or sorted(order) != list(range(rows)):
        raise ValueError('order must be a permutation of row indices')
    if type(nbody) is not int or nbody < 1 or type(iterations) is not int or iterations < 0:
        raise ValueError('expected positive nbody and nonnegative iterations')
    order = tuple(map(int, order))
    if m is not None:
        return m.cache((__name__, G, nbody, order, iterations),
                       lambda: build(G=G, nbody=nbody, order=order, iterations=iterations))
    cx = _conv.Context(G)
    width = 6 * nbody
    interface = BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions
    if not rows:
        cx.temp(1, width)
        shape = cx.shapes[0]
        cx.instructions['DMA'] = 2

        @nki.jit
        def identity(cvel):
            tile = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
            out = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=tile, src=cvel)
            nisa.dma_copy(dst=out, src=tile)
            return out

        return _conv.Kernel(*interface, cx.peak, identity, (shape,), input_names=('cvel',), output_names=('cvel',))

    types = (np.float32,) * 6 + (np.int32, np.float32, np.int32)
    inputs = (cx.temp(1, width), cx.temp(rows, width), cx.temp(rows, width),
              *(cx.temp(rows, 1, nl.int32 if dtype == np.int32 else nl.float32) for dtype in types[3:]))
    result = emit(cx, *inputs, order, iterations)
    names = BINDING.writes if iterations else BINDING.writes[:3]
    outputs = tuple(tile.slot for tile in result[:len(names)])
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(cvel, efc_J, response, target, lower, upper, efc_active, initial_impulse, initial_valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        for index, source in enumerate((cvel, efc_J, response, target, lower, upper, efc_active,
                                        initial_impulse, initial_valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(*interface, cx.peak, kernel, shapes[:len(inputs)], types, output_names=names)
