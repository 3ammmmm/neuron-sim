"""NKI Green–Lagrange strain for independent tetrahedra."""

from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.types import Binding

BINDING = Binding('fem_green_strain', ('gradient', 'valid'), ('strain',))


def emit(cx, gradient, valid):
    """Borrow row-major F and 0/1 validity; return a row-major strain tile."""
    rows = gradient.shape[0]
    columns = []
    for axis in range(3):
        column = cx.temp(rows, 3)
        cx.issue('fill', column, column, 0.)
        for component in range(3):
            cx.issue('copy_if', column.cols(component), gradient.cols(3 * component + axis), valid)
        columns.append(column)

    diagonal = cx.binary('copy', valid)
    strain = cx.temp(rows, 9)
    for first in range(3):
        for second in range(first, 3):
            metric = emit_dot3(cx, columns[first], columns[second])
            target = strain.cols(3 * first + second)
            if first == second:
                cx.issue('sub', target, metric, diagonal)
            else:
                cx.issue('copy', target, metric)
                cx.issue('copy', strain.cols(3 * second + first), metric)
            cx.release(metric)
        cx.release(columns[first])
    cx.release(diagonal)
    cx.issue('scale', strain, strain, 0.5)
    return strain


def build(m=None, G=1, *, rows=1):
    if m is not None:
        return m.cache((__name__, G, rows), lambda: build(None, G, rows=rows))
    cx = Context(G)
    output = emit(cx, cx.temp(rows, 9), cx.temp(rows, 1, nl.int32)).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 3

    @nki.jit
    def kernel(gradient, valid):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=gradient)
        nisa.dma_copy(dst=slots[1], src=valid)
        execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                  shapes[:2], (np.float32, np.int32))


def fem_green_strain(gradient, valid, *, G=1):
    """Simulate float32 (..., 3, 3) gradients with broadcast boolean validity."""
    if gradient.shape[-2:] != (3, 3):
        raise ValueError('expected deformation gradients with shape (..., 3, 3)')
    if gradient.dtype != np.float32:
        raise TypeError('expected float32 gradients')
    shape = gradient.shape[:-2]
    valid = np.broadcast_to(valid, shape)
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean reference validity')
    nenv = shape[0] if shape else 1
    rows = prod(shape[1:])
    result = np.empty(gradient.shape, dtype=np.float32)
    if not rows:
        return result
    data = SimpleNamespace(nenv=nenv, gradient=gradient.reshape(nenv, rows, 9), valid=valid.reshape(nenv, rows, 1))
    program = build(G=G, rows=rows)
    target = result.reshape(nenv, rows, 9)
    for batch, args in enumerate(program.batches(data)):
        chunk = target[batch * 128 * G:(batch + 1) * 128 * G]
        chunk[:] = program.simulate_batch(*args).reshape(128 * G, rows, 9)[:len(chunk)]
    return result
