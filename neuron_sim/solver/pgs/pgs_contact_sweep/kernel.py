"""Fixed-budget block PGS on runtime contact-space tensors."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.tgs.friction_disk_projection import kernel as friction_disk_projection
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pgs_contact_sweep', ('matrix', 'bias', 'friction', 'impulse', 'valid'),
                  ('impulse', 'velocity', 'live', 'exits'))


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def _participation(cx, matrix, valid):
    contacts = valid.shape[1]
    diagonal = cx.temp(1, 3 * contacts)
    for row in range(3 * contacts):
        cx.issue('copy', diagonal.cols(row), matrix.rows(row, 1).cols(row))
    zero = cx.binary('fill', diagonal, 0.)
    positive = cx.binary('greater', diagonal, zero)
    cx.release(zero)
    mask = cx.temp(1, 3 * contacts)
    live = cx.temp(1, contacts, nl.int32)
    for block in range(contacts):
        start = 3 * block
        enabled = cx.temp(1, 1)
        cx.issue('min_cols', enabled, positive.cols(start, 3))
        active = cx.select(valid.cols(block), enabled, 0.)
        cx.release(enabled)
        cx.issue('copy', live.cols(block), active)
        for axis in range(3):
            cx.issue('copy', mask.cols(start + axis), active)
        cx.release(active)
    cx.release(positive)
    safe = cx.select(mask, diagonal, 1.)
    cx.release(diagonal)
    return live, mask, safe


def _off_diagonal(cx, coupling, force, bias, mask, start, width):
    """Read the latest committed impulse, without subtracting a large self term."""
    total = cx.temp(1, width)
    for axis in range(width):
        row = start + axis
        products = cx.binary('mul', coupling[row], force)
        cx.issue('sum_cols', total.cols(axis), products)
        cx.release(products)
    cx.issue('add', total, total, bias.cols(start, width))
    result = cx.select(mask.cols(start, width), total, 0.)
    cx.release(total)
    return result


def emit(cx, matrix, bias, friction, impulse, valid, iterations):
    """Borrow [R,R], [1,R], [1,C], [1,R], [1,C]; omit empty history at zero rounds."""
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    rows = bias.shape[1]
    live, mask, diagonal = _participation(cx, matrix, valid)
    force = cx.select(mask, impulse, 0.)
    mu = cx.select(live, friction, 0.)
    coupling = []
    for row in range(rows):
        coefficients = cx.select(mask, matrix.rows(row, 1), 0.)
        entry = coefficients.cols(row)
        cx.issue('fill', entry, entry, 0.)
        coupling.append(coefficients)

    history = cx.temp(iterations, rows) if iterations else None
    for sweep in range(iterations):
        for block in range(valid.shape[1]):
            start = 3 * block
            for offset, width in ((0, 1), (1, 2)):
                row = start + offset
                other = _off_diagonal(cx, coupling, force, bias, mask, row, width)
                cx.issue('neg', other, other)
                trial = emit_div(cx, other, diagonal.cols(row, width), seed=_vector_recip, steps=0)
                cx.release(other)
                if offset == 0:
                    nonpositive = cx.binary('le', trial, 0.)
                    zero = cx.binary('fill', trial, 0.)
                    cx.issue('copy_if', trial, zero, nonpositive)
                    cx.issue('copy', force.cols(start), trial)
                    cx.release(zero)
                    cx.release(nonpositive)
                else:
                    pair = friction_disk_projection.emit(cx, force.cols(start), mu.cols(block), trial, live.cols(block))
                    cx.issue('copy', force.cols(row, 2), pair)
                    cx.release(pair)
                cx.release(trial)
        cx.issue('copy', history.rows(sweep, 1), force)
    cx.release(mu)
    velocity = _off_diagonal(cx, coupling, force, bias, mask, 0, rows)
    for coefficients in coupling:
        cx.release(coefficients)
    cx.release(mask)
    cx.issue('mul', diagonal, diagonal, force)
    cx.issue('add', velocity, velocity, diagonal)
    cx.release(diagonal)
    return (force, velocity, live, history) if iterations else (force, velocity, live)


def build(m=None, G=1, *, ncontact, iterations):
    if ncontact < 0 or iterations < 0:
        raise ValueError('ncontact and iterations must be nonnegative')
    if m is not None:
        return m.cache((__name__, G, ncontact, iterations),
                       lambda: build(G=G, ncontact=ncontact, iterations=iterations))
    cx = _conv.Context(G)
    interface = BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions
    if not ncontact:
        @nki.jit
        def empty():
            return ()

        return _conv.Kernel(*interface, cx.peak, empty, (), input_names=(), output_names=())
    rows = 3 * ncontact
    inputs = (cx.temp(rows, rows), cx.temp(1, rows), cx.temp(1, ncontact), cx.temp(1, rows),
              cx.temp(1, ncontact, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(matrix, bias, friction, impulse, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((matrix, bias, friction, impulse, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        results = []
        _conv.execute_ops(slots, ops)
        for index in outputs:
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    return _conv.Kernel(*interface, cx.peak, kernel, shapes[:len(inputs)], (np.float32,) * 4 + (np.int32,),
                        output_names=BINDING.writes[:len(outputs)])


def pgs_contact_sweep(matrix, bias, friction, impulse, valid, iterations):
    """Simulate the standalone float32 ports and restore logical contact axes."""
    nenv, contacts = valid.shape
    kernel = build(ncontact=contacts, iterations=iterations)
    data = SimpleNamespace(nenv=nenv, matrix=matrix, bias=bias, friction=friction, impulse=impulse, valid=valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)] if contacts else []
    shapes = (bias.shape, bias.shape, valid.shape, (nenv, iterations, contacts, 3))
    results = []
    for index, shape in enumerate(shapes):
        dtype = bool if index == 2 else np.float32
        if not all(shape):
            results.append(np.empty(shape, dtype))
        else:
            values = np.concatenate([batch[index] for batch in batches])[:nenv]
            results.append(values.reshape(shape).astype(dtype, copy=False))
    return tuple(results)
