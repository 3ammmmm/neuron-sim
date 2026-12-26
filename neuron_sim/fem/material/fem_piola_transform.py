"""First Piola stress from runtime deformation gradients and material stresses."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import emit_mat_mat
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="fem_piola_transform",
    summary="First Piola stress from runtime deformation gradients and material stresses.",
    reference=(),
    kernel=("build", "BINDING", "emit", "fem_first_piola"),
    static=(),
    host=(),
    device_entry="fem_first_piola",
    status="chip",
    internal=False,
)

BINDING = Binding('fem_piola_transform', ('gradient', 'second_piola', 'valid'), ('first_piola',))


def emit(cx, gradient, second_piola, valid, *, done=None):
    """Borrow row-major F, S and int32 validity; return a new row-major P tile.

    done, when given, is called with gradient and then second_piola, each once it is read for the last
    time, so the caller may release it; it changes no operation.
    """
    operands = []
    for source in (gradient, second_piola):
        masked = cx.temp(*source.shape)
        cx.issue('fill', masked, masked, 0.)
        for component in range(9):
            cx.issue('copy_if', masked.cols(component), source.cols(component), valid)
        operands.append(masked)
        if done is not None:
            done(source)
    result = emit_mat_mat(cx, *operands)
    for masked in operands:
        cx.release(masked)
    return result


def build(m=None, G=1, *, rows=1):
    if m is not None:
        return m.cache((__name__, G, rows), lambda: build(None, G, rows=rows))
    cx = Context(G)
    output = emit(cx, cx.temp(rows, 9), cx.temp(rows, 9), cx.temp(rows, 1, nl.int32)).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 4

    @nki.jit
    def kernel(gradient, second_piola, valid):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=gradient)
        nisa.dma_copy(dst=slots[1], src=second_piola)
        nisa.dma_copy(dst=slots[2], src=valid)
        execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                  shapes[:3], (np.float32, np.float32, np.int32))


def fem_first_piola(gradient, second_piola, valid, *, G=1):
    """Simulate first Piola stress on float32 (nenv, nelem, 3, 3) tensors."""
    if gradient.ndim != 4 or gradient.shape[-2:] != (3, 3) or second_piola.shape != gradient.shape:
        raise ValueError('expected gradient and second Piola stress (nenv, nelem, 3, 3)')
    if gradient.dtype != np.float32 or second_piola.dtype != np.float32:
        raise TypeError('expected float32 gradient and stress')
    nenv, rows = gradient.shape[:2]
    valid = np.broadcast_to(valid, (nenv, rows))
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean reference validity')
    result = np.empty_like(gradient, order='C')
    if not result.size:
        return result
    data = SimpleNamespace(nenv=nenv, gradient=gradient, second_piola=second_piola, valid=valid)
    program = build(G=G, rows=rows)
    batch_size = 128 * G
    for batch, args in enumerate(program.batches(data)):
        chunk = result[batch * batch_size:(batch + 1) * batch_size]
        chunk[:] = program.simulate_batch(*args).reshape(batch_size, rows, 3, 3)[:len(chunk)]
    return result
