"""NKI Green–Lagrange strain from resident tangent gradients."""

from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="surface_tangent_green_strain",
    summary="Green-Lagrange strain kernel from resident tangent gradients.",
    reference=(),
    kernel=("build", "BINDING", "emit", "surface_green_strain"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding('surface_green_strain', ('gradient', 'valid'), ('strain',))


def emit(cx, gradient, valid):
    """Borrow row-major F and float32 0/1 validity; return row-major strain."""
    rows = gradient.shape[0]
    columns = (cx.temp(rows, 3), cx.temp(rows, 3))
    for index, column in enumerate(columns):
        cx.issue('fill', column, column, 0.)
        for axis in range(3):
            cx.issue('copy_if', column.cols(axis), gradient.cols(2 * axis + index), valid)

    strain = cx.temp(rows, 4)
    for index, column in enumerate(columns):
        square = emit_dot3(cx, column, column)
        cx.issue('sub', strain.cols(3 * index), square, valid)
        cx.release(square)
    shear = emit_dot3(cx, *columns)
    for index in (1, 2):
        cx.issue('copy', strain.cols(index), shear)
    cx.release(shear)
    for column in columns:
        cx.release(column)
    cx.issue('scale', strain, strain, 0.5)
    return strain


def build(m=None, G=1, *, rows=1):
    if m is not None:
        return m.cache((__name__, G, rows), lambda: build(None, G, rows=rows))
    cx = Context(G)
    output = emit(cx, cx.temp(rows, 6), cx.temp(rows, 1)).slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = 3

    @nki.jit
    def kernel(gradient, valid):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=gradient)
        nisa.dma_copy(dst=slots[1], src=valid)
        execute_ops(slots, ops)
        strain = nl.ndarray(shapes[output], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=strain, src=slots[output])
        return strain

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel, shapes[:2])


def surface_green_strain(gradient, valid, *, G=1):
    """Simulate float32 (..., 3, 2) gradients with broadcast boolean validity."""
    if gradient.shape[-2:] != (3, 2):
        raise ValueError('expected tangent gradients with shape (..., 3, 2)')
    if gradient.dtype != np.float32:
        raise TypeError('expected float32 gradients')
    shape = gradient.shape[:-2]
    valid = np.broadcast_to(valid, shape)
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean reference validity')
    nenv = shape[0] if shape else 1
    rows = prod(shape[1:])
    data = SimpleNamespace(nenv=nenv, gradient=gradient.reshape(nenv, rows, 6), valid=valid.reshape(nenv, rows, 1))
    result = np.empty((nenv, rows, 4), np.float32)
    if rows and nenv:
        program = build(G=G, rows=rows)
        for batch, args in enumerate(program.batches(data)):
            start = batch * 128 * G
            chunk = result[start:start + 128 * G]
            chunk[:] = program.simulate_batch(*args).reshape(128 * G, rows, 4)[:len(chunk)]
    return result.reshape(*shape, 2, 2)
