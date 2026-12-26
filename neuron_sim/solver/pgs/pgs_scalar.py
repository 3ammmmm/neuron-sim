"""Fixed-budget scalar PGS on the standalone row-space ports."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="pgs_scalar",
    summary="Fixed-budget scalar projected Gauss-Seidel on standalone row-space ports.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding('pgs_scalar', ('matrix', 'rhs', 'efc_force', 'efc_active', 'unilateral'),
                  ('efc_force', 'residual'))


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def _other(cx, coefficients, force, active):
    products = cx.binary('mul', coefficients, force)
    total = cx.temp(1, 1)
    cx.issue('sum_cols', total, products)
    cx.release(products)
    result = cx.select(active, total, 0.)
    cx.release(total)
    return result


def emit(cx, matrix, rhs, efc_force, efc_active, unilateral, iterations):
    """Borrow [R,R] and [1,R] tiles; return two new [1,R] tiles."""
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    rows = rhs.shape[1]
    if not rows:
        return cx.temp(1, 0), cx.temp(1, 0)
    force = cx.select(efc_active, efc_force, 0.)
    target = cx.select(efc_active, rhs, 0.)
    diagonal = cx.temp(1, rows)
    coupling = []
    for row in range(rows):
        coefficients = cx.select(efc_active, matrix.rows(row, 1), 0.)
        entry = coefficients.cols(row)
        cx.issue('copy', diagonal.cols(row), entry)
        cx.issue('fill', entry, entry, 0.)
        coupling.append(coefficients)
    safe = cx.select(efc_active, diagonal, 1.)
    cx.release(diagonal)

    zero = cx.binary('fill', force.cols(0), 0.)
    for _ in range(iterations):
        for row, coefficients in enumerate(coupling):
            other = _other(cx, coefficients, force, efc_active.cols(row))
            cx.issue('sub', other, target.cols(row), other)
            candidate = emit_div(cx, other, safe.cols(row), seed=_vector_recip, steps=0)
            cx.release(other)
            dest = force.cols(row)
            cx.issue('copy', dest, candidate)
            negative = cx.binary('lt', candidate, 0.)
            cx.issue('copy_if', candidate, zero, negative)
            cx.release(negative)
            cx.issue('copy_if', dest, candidate, unilateral.cols(row))
            cx.release(candidate)
    cx.release(zero)

    residual = cx.binary('mul', safe, force)
    cx.release(safe)
    for row, coefficients in enumerate(coupling):
        other = _other(cx, coefficients, force, efc_active.cols(row))
        dest = residual.cols(row)
        cx.issue('add', dest, dest, other)
        cx.release(other)
        cx.release(coefficients)
    cx.issue('sub', residual, residual, target)
    cx.release(target)
    return force, residual


def build(m=None, G=1, *, rows, iterations):
    """Specialize only the physical batch width, row count and sweep budget."""
    if rows < 0 or iterations < 0:
        raise ValueError('rows and iterations must be nonnegative')
    if m is not None:
        return m.cache((__name__, G, rows, iterations), lambda: build(G=G, rows=rows, iterations=iterations))
    cx = _conv.Context(G)
    interface = BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions
    if not rows:
        @nki.jit
        def empty():
            return ()

        return _conv.Kernel(*interface, cx.peak, empty, (), input_names=(), output_names=())

    inputs = (cx.temp(rows, rows), cx.temp(1, rows), cx.temp(1, rows),
              cx.temp(1, rows, nl.int32), cx.temp(1, rows, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(matrix, rhs, efc_force, efc_active, unilateral):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((matrix, rhs, efc_force, efc_active, unilateral)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(*interface, cx.peak, kernel, shapes[:len(inputs)], (np.float32,) * 3 + (np.int32,) * 2)
