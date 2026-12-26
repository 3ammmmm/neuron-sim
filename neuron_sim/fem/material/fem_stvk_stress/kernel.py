"""NKI isotropic second Piola–Kirchhoff stress for tetrahedra."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.types import Binding

BINDING = Binding('fem_stvk_stress', ('strain', 'lame_lambda', 'lame_mu', 'valid'), ('stress',))


def emit(cx, strain, lame_lambda, lame_mu, valid, *, done=None):
    """Borrow row-major strain, per-row coefficients and 0/1 validity; return full stress.

    done, when given, is called with strain once it is read for the last time, so the caller may copy it
    out and release it; it changes no operation.
    """
    rows = strain.shape[0]
    stress = cx.temp(rows, 9)
    cx.issue('fill', stress, stress, 0.)
    for component in range(9):
        cx.issue('copy_if', stress.cols(component), strain.cols(component), valid)
    if done is not None:
        done(strain)

    pressure = cx.temp(rows, 1)
    twice_mu = cx.temp(rows, 1)
    for target, source in ((pressure, lame_lambda), (twice_mu, lame_mu)):
        cx.issue('fill', target, target, 0.)
        cx.issue('copy_if', target, source, valid)
    trace = cx.binary('add', stress.cols(0), stress.cols(4))
    cx.issue('add', trace, trace, stress.cols(8))
    cx.issue('mul', pressure, pressure, trace)
    cx.release(trace)
    cx.issue('scale', twice_mu, twice_mu, 2.)
    for component in range(9):
        entry = stress.cols(component)
        cx.issue('mul', entry, entry, twice_mu)
    cx.release(twice_mu)
    for component in (0, 4, 8):
        entry = stress.cols(component)
        cx.issue('add', entry, entry, pressure)
    cx.release(pressure)
    return stress


def build(m=None, G=1, *, rows=1):
    if m is not None:
        return m.cache((__name__, G, rows), lambda: build(None, G, rows=rows))
    cx = Context(G)
    output = emit(cx, cx.temp(rows, 9), cx.temp(rows, 1), cx.temp(rows, 1), cx.temp(rows, 1, nl.int32)).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 5

    @nki.jit
    def kernel(strain, lame_lambda, lame_mu, valid):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=strain)
        nisa.dma_copy(dst=slots[1], src=lame_lambda)
        nisa.dma_copy(dst=slots[2], src=lame_mu)
        nisa.dma_copy(dst=slots[3], src=valid)
        execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:4], (np.float32, np.float32, np.float32, np.int32))


def fem_stvk_stress(strain, lame_lambda, lame_mu, valid, *, G=1):
    """Simulate (nenv, nelem, 3, 3) strain with shared per-element Lamé parameters."""
    if strain.ndim != 4 or strain.shape[-2:] != (3, 3):
        raise ValueError('expected strain (nenv, nelem, 3, 3)')
    nenv, rows = strain.shape[:2]
    if lame_lambda.shape != (rows,) or lame_mu.shape != (rows,):
        raise ValueError('expected one Lamé parameter per element (nelem,)')
    if any(field.dtype != np.float32 for field in (strain, lame_lambda, lame_mu)):
        raise TypeError('expected float32 strain and Lamé parameters')
    valid = np.broadcast_to(valid, (nenv, rows))
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean reference validity')
    result = np.empty_like(strain, order='C')
    if not result.size:
        return result
    data = SimpleNamespace(nenv=nenv, strain=strain, valid=valid,
                           lame_lambda=np.broadcast_to(lame_lambda, valid.shape),
                           lame_mu=np.broadcast_to(lame_mu, valid.shape))
    program = build(G=G, rows=rows)
    batch_size = 128 * G
    for batch, args in enumerate(program.batches(data)):
        chunk = result[batch * batch_size:(batch + 1) * batch_size]
        chunk[:] = program.simulate_batch(*args).reshape(batch_size, rows, 3, 3)[:len(chunk)]
    return result
