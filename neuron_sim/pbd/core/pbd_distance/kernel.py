"""Independent PBD pair projections on resident particle tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('pbd_distance', ('xpos', 'invmass', 'rest_length', 'valid'),
                  ('move_first', 'move_second', 'solvable'))


def _normalize(cx, delta, exact=False):
    """Normalize in place, scaling extreme rows before squaring without a distance cutoff. ``exact`` takes the
    GpSimd rsqrt (``prim_rsqrt.emit_rsqrt``) instead of the table and Newton steps."""
    magnitude = cx.binary('abs', delta)
    cx.issue('neg', magnitude, magnitude)
    largest = cx.temp(delta.shape[0], 1)
    cx.issue('min_cols', largest, magnitude)
    cx.release(magnitude)
    cx.issue('neg', largest, largest)
    scale = cx.binary('fill', largest, 1.)
    undo = cx.binary('fill', largest, 1.)
    constant = cx.temp(*largest.shape)
    for comparison, bound, exponent in (('lt', 2.**-40, 96), ('ge', 2.**40, -80)):
        mask = cx.binary(comparison, largest, bound)
        for tile, power in ((scale, exponent), (undo, -exponent)):
            cx.issue('fill', constant, constant, 2.**power)
            cx.issue('copy_if', tile, constant, mask)
        cx.release(mask)
    cx.release(constant)
    cx.release(largest)
    for axis in range(3):
        cx.issue('mul', delta.cols(axis), delta.cols(axis), scale)
    cx.release(scale)
    squares = cx.binary('mul', delta, delta)
    norm2 = cx.temp(delta.shape[0], 1)
    cx.issue('sum_cols', norm2, squares)
    cx.release(squares)
    zero = cx.binary('fill', norm2, 0.)
    positive = cx.binary('greater', norm2, zero)
    cx.release(zero)
    safe = cx.select(positive, norm2, 1.)
    cx.release(positive)
    inverse = emit_rsqrt(cx, safe, exact=exact)
    cx.release(safe)
    for axis in range(3):
        cx.issue('mul', delta.cols(axis), delta.cols(axis), inverse)
    finite = cx.binary('lt', norm2, float('inf'))
    factor = cx.select(finite, inverse, 1.)
    cx.release(finite)
    cx.release(inverse)
    cx.issue('mul', norm2, norm2, factor)
    cx.release(factor)
    cx.issue('mul', norm2, norm2, undo)
    cx.release(undo)
    return norm2


def emit(cx, model, constants):
    fields = cx.fields
    first, second = model.T
    start = conv.gather_static(cx, fields['xpos'], first)
    delta = conv.gather_static(cx, fields['xpos'], second)
    cx.issue('sub', delta, delta, start)
    cx.release(start)
    length = _normalize(cx, delta, exact=True)
    weights = [conv.gather_static(cx, fields['invmass'], indices) for indices in (first, second)]
    total = cx.binary('add', *weights)
    zero = cx.binary('fill', total, 0.)
    movable = cx.binary('greater', total, zero)
    separated = cx.binary('greater', length, zero)
    cx.release(zero)
    cx.issue('mul', movable, movable, separated)
    cx.release(separated)
    active = cx.select(fields['valid'], movable, 0.)
    cx.release(movable)
    cx.issue('copy', fields['solvable'], active)
    divisor = cx.select(active, total, 1.)
    cx.release(total)
    cx.issue('sub', length, length, fields['rest_length'])
    error = cx.select(active, length, 0.)
    cx.release(length)
    cx.release(active)
    for axis in range(3):
        cx.issue('mul', delta.cols(axis), delta.cols(axis), error)
    cx.release(error)
    for name, weight in zip(BINDING.writes[:2], weights, strict=True):
        share = emit_div(cx, weight, divisor, exact=True)
        cx.release(weight)
        if name == 'move_second':
            cx.issue('neg', share, share)
        for axis in range(3):
            cx.issue('mul', fields[name].cols(axis), delta.cols(axis), share)
        cx.release(share)
    cx.release(divisor)
    cx.release(delta)


def build(endpoints, nparticle, G=1):
    pairs = np.asarray(endpoints)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError('expected integer endpoint pairs')
    if np.any(pairs < 0) or np.any(pairs >= nparticle):
        raise ValueError('endpoint outside particle range')
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        rows = nparticle if name in ('xpos', 'invmass') else len(pairs)
        width = 3 if name in ('xpos', 'move_first', 'move_second') else 1
        dtype = nl.int32 if name in ('valid', 'solvable') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx, pairs, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def distance_kernel(xpos, invmass, rest_length, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((xpos, invmass, rest_length, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       distance_kernel, shapes[:len(BINDING.reads)], (np.float32,) * 3 + (np.int32,))
