"""Newton direction for independent SPD systems, using resident Cholesky tiles."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('_newton_direction', ('h', 'grad'), ('direction',))


def emit(cx, h, grad):
    """Consume exclusive work tiles: h becomes L, grad becomes the direction.

    Lower the caller's combined stream with _chol.execute_ops. Both work
    tiles remain caller-owned; no factor or scratch spills to HBM here.
    """
    if grad.shape != (h.shape[0], 1):
        raise ValueError('expected one gradient column per matrix')
    inverse, failed = _chol.emit_factor(cx, h)
    cx.release(failed)
    _chol.emit_solve(cx, h, inverse, grad)
    cx.release(inverse)
    cx.issue('neg', grad, grad)
    return grad


def build(m=None, G=1, *, nv=None):
    if m is not None:
        size = m.nv if nv is None else nv
        return m.cache((__name__, G, size), lambda: build(G=G, nv=size))
    if type(nv) is not int or nv < 1:
        raise ValueError('nv must be a positive build-time integer')
    cx = _conv.Context(G)
    h = cx.temp(nv, nv)
    grad = cx.temp(nv, 1)
    direction = emit(cx, h, grad)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    matrix_index, grad_index, out_index = h.slot, grad.slot, direction.slot
    matrix_shape, vector_shape = shapes[matrix_index], shapes[grad_index][:3]
    cx.instructions['DMA'] += 3

    @nki.jit
    def kernel(h, grad):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[matrix_index], src=h)
        nisa.dma_copy(dst=slots[grad_index], src=grad.reshape(shapes[grad_index]))
        _chol.execute_ops(slots, ops)
        output = nl.ndarray(vector_shape, dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[out_index].reshape(vector_shape))
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.peak, kernel, (matrix_shape, vector_shape))
