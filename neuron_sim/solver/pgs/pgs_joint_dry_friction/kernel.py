"""Fixed-order dry friction on standalone velocity and constraint ports."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pgs_joint_dry_friction',
                  ('qvel', 'efc_J', 'response', 'efc_frictionloss', 'dt', 'valid', 'impulse'),
                  ('qvel', 'impulse', 'efc_vel', 'active', 'sticking', 'history'))


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def _expand(cx, scalar, width):
    result = cx.temp(1, width, cx.dtypes[scalar.slot])
    for col in range(width):
        cx.issue('copy', result.cols(col), scalar)
    return result


def _dot(cx, dest, left, right):
    products = cx.binary('mul', left, right)
    cx.issue('sum_cols', dest, products)
    cx.release(products)


def _visit(cx, velocity, jac, response, old, safe, bound, active, sticking):
    speed = cx.temp(1, 1)
    _dot(cx, speed, jac, velocity)
    target = cx.select(active, speed, 0.)
    cx.release(speed)
    correction = emit_div(cx, target, safe, seed=_vector_recip, steps=0)
    cx.release(target)
    projected = cx.binary('sub', old, correction)
    cx.release(correction)
    lower = cx.binary('neg', bound)
    above = cx.binary('greater', projected, bound)
    below = cx.binary('greater', lower, projected)
    cx.issue('copy_if', projected, bound, above)
    cx.issue('copy_if', projected, lower, below)
    if sticking is not None:
        cx.issue('add', above, above, below)
        cx.issue('fill', lower, lower, 0.)
        cx.issue('copy', sticking, active)
        cx.issue('copy_if', sticking, lower, above)
    cx.release(lower)
    cx.release(above)
    cx.release(below)
    delta = cx.binary('sub', projected, old)
    cx.issue('copy', old, projected)
    cx.release(projected)
    change = _expand(cx, delta, velocity.shape[1])
    cx.release(delta)
    cx.issue('mul', change, response, change)
    cx.issue('add', velocity, velocity, change)
    cx.release(change)


def emit(cx, qvel, efc_J, response, efc_frictionloss, dt, valid, impulse, iterations):
    """Borrow input tiles. Omit the empty history port for zero sweeps."""
    rows, nv = efc_J.shape
    velocity = cx.binary('copy', qvel)
    diagonal = cx.temp(1, rows)
    coefficients = []
    for row in range(rows):
        mask = _expand(cx, valid.cols(row), nv)
        jac = cx.select(mask, efc_J.rows(row, 1), 0.)
        column = cx.select(mask, response.rows(row, 1), 0.)
        cx.release(mask)
        _dot(cx, diagonal.cols(row), jac, column)
        coefficients.append((jac, column))

    limit = cx.select(valid, efc_frictionloss, 0.)
    step = _expand(cx, dt, rows)
    cx.issue('mul', limit, limit, step)
    cx.release(step)
    zero = cx.binary('fill', limit, 0.)
    live = cx.binary('greater', diagonal, zero)
    active = cx.binary('greater', limit, zero)
    cx.release(zero)
    cx.issue('mul', active, active, live)
    total = cx.select(live, impulse, 0.)
    cx.release(live)
    safe = cx.select(active, diagonal, 1.)
    cx.release(diagonal)
    sticking = cx.binary('fill', limit, 0.)
    history = cx.temp(iterations, rows) if iterations else None
    for sweep in range(iterations):
        for row, (jac, column) in enumerate(coefficients):
            last = sticking.cols(row) if sweep == iterations - 1 else None
            _visit(cx, velocity, jac, column, total.cols(row), safe.cols(row), limit.cols(row),
                   active.cols(row), last)
        cx.issue('copy', history.rows(sweep, 1), total)
    cx.release(safe)
    cx.release(limit)
    speeds = cx.temp(1, rows)
    for row, (jac, column) in enumerate(coefficients):
        _dot(cx, speeds.cols(row), jac, velocity)
        cx.release(jac)
        cx.release(column)
    flags = []
    for value in (active, sticking):
        flag = cx.temp(1, rows, nl.int32)
        cx.issue('copy', flag, value)
        cx.release(value)
        flags.append(flag)
    result = velocity, total, speeds, *flags
    return (*result, history) if iterations else result


def build(m=None, G=1, *, rows, nv, iterations=1):
    """Specialize the row count, generalized width and fixed sweep count."""
    if any(type(size) is not int or size < 0 for size in (rows, nv, iterations)) or not nv:
        raise ValueError('expected positive nv and nonnegative rows and iterations')
    if m is not None:
        return m.cache((__name__, G, rows, nv, iterations),
                       lambda: build(G=G, rows=rows, nv=nv, iterations=iterations))
    cx = _conv.Context(G)
    interface = BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions
    velocity = cx.temp(1, nv)
    if not rows:
        @nki.jit
        def identity(qvel):
            tile = nl.ndarray(qvel.shape, nl.float32, buffer=nl.sbuf)
            out = nl.ndarray(qvel.shape, nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=tile, src=qvel)
            nisa.dma_copy(dst=out, src=tile)
            return out

        cx.instructions['DMA'] = 2
        return _conv.Kernel(*interface, cx.peak, identity, tuple(cx.shapes),
                            input_names=('qvel',), output_names=('qvel',))
    inputs = (velocity, cx.temp(rows, nv), cx.temp(rows, nv), cx.temp(1, rows), cx.temp(1, 1),
              cx.temp(1, rows, nl.int32), cx.temp(1, rows))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(qvel, efc_J, response, efc_frictionloss, dt, valid, impulse):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((qvel, efc_J, response, efc_frictionloss, dt, valid, impulse)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(*interface, cx.peak, kernel, shapes[:len(inputs)], (np.float32,) * 5 + (np.int32, np.float32),
                        output_names=BINDING.writes[:len(outputs)])
