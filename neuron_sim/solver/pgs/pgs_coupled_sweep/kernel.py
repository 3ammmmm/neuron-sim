"""Static-order box-constrained PGS on independent resident row blocks."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.pgs.pgs_scalar import _other, _vector_recip
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pgs_coupled_sweep', ('matrix', 'rhs', 'lower', 'upper', 'efc_force', 'efc_active'),
                  ('efc_force', 'residual', 'state'))
INACTIVE, ZERO_RESPONSE, FREE, LOWER, UPPER, FIXED = range(6)


def _state(cx, force, lower, upper, active, live):
    state = cx.temp(*force.shape, nl.int32)
    value = cx.temp(*force.shape, nl.int32)
    cx.issue('fill', state, state, INACTIVE)
    cx.issue('fill', value, value, ZERO_RESPONSE)
    cx.issue('copy_if', state, value, active)
    position = cx.temp(*force.shape, nl.int32)
    cx.issue('fill', position, position, UPPER)
    below = cx.binary('greater', upper, force)
    cx.issue('fill', value, value, FREE)
    cx.issue('copy_if', position, value, below)
    cx.release(below)
    above = cx.binary('greater', force, lower)
    cx.issue('fill', value, value, LOWER)
    cx.issue('copy_if', value, position, above)
    cx.release(above)
    magnitude = cx.binary('abs', force)
    ordered = cx.binary('ge', magnitude, 0.)
    cx.release(magnitude)
    cx.issue('fill', position, position, FREE)
    cx.issue('copy_if', position, value, ordered)
    cx.release(ordered)
    distinct = cx.binary('greater', upper, lower)
    cx.issue('fill', value, value, FIXED)
    cx.issue('copy_if', value, position, distinct)
    cx.release(distinct)
    cx.issue('copy_if', state, value, live)
    cx.release(position)
    cx.release(value)
    return state


def emit(cx, matrix, rhs, lower, upper, efc_force, efc_active, order, iterations):
    """Borrow the input tiles; keep one current force vector throughout the scan."""
    rows = rhs.shape[1]
    diagonal = cx.temp(1, rows)
    for row in range(rows):
        cx.issue('copy', diagonal.cols(row), matrix.rows(row, 1).cols(row))
    magnitude = cx.binary('abs', diagonal)
    zero = cx.binary('le', magnitude, 0.)
    cx.release(magnitude)
    live = cx.binary('fill', diagonal, 0.)
    one = cx.binary('fill', diagonal, 1.)
    cx.issue('copy_if', live, one, efc_active)
    cx.issue('fill', one, one, 0.)
    cx.issue('copy_if', live, one, zero)
    cx.release(one)
    cx.release(zero)
    safe = cx.select(live, diagonal, 1.)
    cx.release(diagonal)
    force = cx.select(live, efc_force, 0.)
    target = cx.select(live, rhs, 0.)
    coupling = []
    for row in range(rows):
        coefficients = cx.select(live, matrix.rows(row, 1), 0.)
        entry = coefficients.cols(row)
        cx.issue('fill', entry, entry, 0.)
        coupling.append(coefficients)

    for _ in range(iterations):
        for row in order:
            numerator = _other(cx, coupling[row], force, live.cols(row))
            cx.issue('sub', numerator, target.cols(row), numerator)
            candidate = emit_div(cx, numerator, safe.cols(row), seed=_vector_recip, steps=0)
            cx.release(numerator)
            for bound, left, right in ((lower, lower.cols(row), candidate), (upper, candidate, upper.cols(row))):
                outside = cx.binary('greater', left, right)
                cx.issue('copy_if', candidate, bound.cols(row), outside)
                cx.release(outside)
            cx.issue('copy_if', force.cols(row), candidate, live.cols(row))
            cx.release(candidate)

    residual = cx.binary('mul', safe, force)
    cx.release(safe)
    for row, coefficients in enumerate(coupling):
        other = _other(cx, coefficients, force, live.cols(row))
        dest = residual.cols(row)
        cx.issue('add', dest, dest, other)
        cx.release(other)
        cx.release(coefficients)
    cx.issue('sub', residual, residual, target)
    cx.release(target)
    state = _state(cx, force, lower, upper, efc_active, live)
    cx.release(live)
    return force, residual, state


def build(m=None, G=1, *, order, iterations, rows=None):
    """Specialize a shared row permutation and sweep count, never frame data."""
    order = tuple(order)
    if rows is None:
        rows = len(order)
    if not all(type(row) is int or isinstance(row, np.integer) for row in order) or sorted(order) != list(range(rows)):
        raise ValueError('order must be a permutation of row indices')
    if not rows or type(iterations) is not int or iterations < 0:
        raise ValueError('expected a nonempty block and a nonnegative integer iteration count')
    order = tuple(map(int, order))
    if m is not None:
        return m.cache((__name__, G, order, iterations), lambda: build(G=G, order=order, iterations=iterations))
    cx = _conv.Context(G)
    inputs = (cx.temp(rows, rows), *(cx.temp(1, rows) for _ in range(4)), cx.temp(1, rows, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, order, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(matrix, rhs, lower, upper, efc_force, efc_active):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((matrix, rhs, lower, upper, efc_force, efc_active)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 5 + (np.int32,))
