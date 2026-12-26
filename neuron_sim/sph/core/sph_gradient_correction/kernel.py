"""Runtime undirected SPH moments and first-order field reconstruction."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sph_gradient_correction',
                  ('pos', 'volume', 'valid', 'pair', 'pair_valid', 'grad_i', 'scalar', 'vector'),
                  ('moment', 'correction', 'neighbor_count', 'rank', 'corrected', 'no_response',
                   'scalar_grad', 'vector_grad'))
_OUTPUTS = (((3, 3), np.float32), ((3, 3), np.float32), ((), np.int32), ((), np.int32),
            ((), bool), ((), bool), ((3,), np.float32), ((3, 3), np.float32))


def _issue(cx, op, dst, source, other):
    cx.ops.append((op, dst.ref(), source.ref(), other.ref()))
    cx.instructions['Vector'] += 1


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'match':
            dst = _conv._view(slots, dest)
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left), op=nl.equal,
                               data2=_conv._view(slots, right).broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
        elif op == 'mask':
            dst = _conv._view(slots, dest)
            nisa.tensor_copy_predicated(dst=dst, src=_conv._view(slots, left),
                                        predicate=_conv._view(slots, right).view(nl.uint32).broadcast(3, dst.shape[3]))
        elif op == 'route':
            dst = _conv._view(slots, dest)
            nisa.tensor_copy_predicated(dst=dst, src=_conv._view(slots, left).broadcast(2, dst.shape[2]),
                                        predicate=_conv._view(slots, right).view(nl.uint32).broadcast(3, dst.shape[3]))
        elif op == 'scale_rows':
            dst = _conv._view(slots, dest)
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left), op=nl.multiply,
                               data2=_conv._view(slots, right).broadcast(3, dst.shape[3]), engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _scaled(cx, values, factor):
    result = cx.temp(*values.shape)
    _issue(cx, 'scale_rows', result, values, factor)
    return result


def _masked(cx, source, mask):
    result = cx.binary('fill', source, 0.)
    _issue(cx, 'mask', result, source, mask)
    return result


def _finite(cx, values):
    exponent = cx.binary('mask_bits', values, 0x7f800000)
    bits = cx.binary('lt', exponent, float('inf'))
    result = cx.temp(values.shape[0], 1)
    cx.issue('min_cols', result, bits)
    _math._release(cx, exponent, bits)
    return result


def _assemble(cx):
    pos, volume, valid, pair, enabled, grad, scalar, vector = (cx.fields[name] for name in BINDING.reads)
    particles, slots = pos.shape[0], pair.shape[0]
    samples = _math._join(cx, pos, scalar, vector, volume)
    active = _finite(cx, samples)
    positive = cx.binary('ge', volume, 2.**-149)
    cx.issue('mul', active, active, positive)
    cx.issue('mul', active, active, valid)
    packed = _math._join(cx, samples, active)
    _math._release(cx, samples, positive, active)
    ordinal = cx.temp(particles, 1, nl.int32)
    matches = cx.temp(slots, 1, nl.int32)
    ends = [cx.temp(slots, 9) for end in range(2)]
    for endpoint in ends:
        cx.issue('fill', endpoint, endpoint, 0.)
    for particle in range(particles):
        index = ordinal.rows(particle, 1)
        cx.issue('fill', index, index, particle)
        for end, endpoint in enumerate(ends):
            _issue(cx, 'match', matches, pair.cols(end), index)
            _issue(cx, 'route', endpoint, packed.rows(particle, 1), matches)
    _math._release(cx, packed, matches)
    keep = _finite(cx, grad)
    for mask in (enabled, ends[0].cols(8), ends[1].cols(8)):
        cx.issue('mul', keep, keep, mask)
    clean = [_masked(cx, source, keep) for source in (*ends, grad)]
    _math._release(cx, *ends)
    first, second, clean_grad = clean
    delta = cx.binary('sub', second.cols(0, 7), first.cols(0, 7))
    sums = cx.temp(particles, 21)
    count = cx.temp(particles, 1, nl.int32)
    owner = cx.temp(particles, 1, nl.int32)
    term = cx.temp(particles, 21)
    cx.issue('fill', sums, sums, 0.)
    cx.issue('fill', count, count, 0)
    contributions = []
    for other in (second, first):
        weight = _scaled(cx, clean_grad, other.cols(7))
        product = cx.temp(slots, 21)
        for axis in range(3):
            _issue(cx, 'scale_rows', product.cols(7 * axis, 7), delta, weight.cols(axis))
        contributions.append(product)
        cx.release(weight)
    for slot in range(slots):
        for end, product in enumerate(contributions):
            _issue(cx, 'match', owner, ordinal, pair.rows(slot, 1).cols(end))
            cx.issue('mul_rows', owner, owner, keep.rows(slot, 1))
            cx.issue('add', count, count, owner)
            cx.issue('fill', term, term, 0.)
            _issue(cx, 'route', term, product.rows(slot, 1), owner)
            cx.issue('add', sums, sums, term)
    _math._release(cx, ordinal, *clean, keep, delta, owner, term, *contributions)
    return sums, count


def _inverse(cx, value, mask):
    return emit_recip_or(cx, value, mask, 0., seed=lambda context, arg: context.binary('recip_exact', arg), steps=0)


def _rotate(cx, first, second):
    """One-sided Jacobi step; avoid forming small eigenvalues by subtraction."""
    aa = _math.emit_dot3(cx, first, first)
    bb = _math.emit_dot3(cx, second, second)
    twice = _math.emit_dot3(cx, first, second)
    cx.issue('add', twice, twice, twice)
    diff = cx.binary('sub', bb, aa)
    magnitude = cx.binary('abs', diff)
    square = cx.binary('mul', diff)
    cross = cx.binary('mul', twice)
    cx.issue('add', square, square, cross)
    active = cx.binary('ge', square, 2.**-120)
    safe = cx.select(active, square, 1.)
    root = emit_rsqrt(cx, safe, steps=1)
    cx.issue('mul', root, root, safe)
    cx.issue('add', root, root, magnitude)
    reciprocal = _inverse(cx, root, active)
    tangent = cx.binary('mul', twice, reciprocal)
    negative = cx.binary('lt', diff, 0.)
    opposite = cx.binary('neg', tangent)
    cx.issue('copy_if', tangent, opposite, negative)
    _math._release(cx, aa, bb, twice, diff, magnitude, square, cross, active, safe, root, reciprocal,
                   negative, opposite)
    norm = cx.binary('mul', tangent)
    cx.issue('offset', norm, norm, 1.)
    cosine = emit_rsqrt(cx, norm, steps=1)
    sine = cx.binary('mul', tangent, cosine)
    left = _scaled(cx, first, cosine)
    right = _scaled(cx, second, cosine)
    subtract = _scaled(cx, second, sine)
    add = _scaled(cx, first, sine)
    cx.issue('sub', first, left, subtract)
    cx.issue('add', second, right, add)
    _math._release(cx, tangent, norm, cosine, sine, left, right, subtract, add)


def _maximum(cx, values):
    negated = cx.binary('neg', values)
    result = cx.temp(values.shape[0], 1)
    cx.issue('min_cols', result, negated)
    cx.issue('neg', result, result)
    cx.release(negated)
    return result


def _rank(cx, matrix):
    work = cx.binary('copy', matrix)
    rows = [work.cols(3 * axis, 3) for axis in range(3)]
    for _sweep in range(4):
        for first, second in ((0, 1), (0, 2), (1, 2)):
            _rotate(cx, rows[first], rows[second])
    squared = [_math.emit_dot3(cx, row, row) for row in rows]
    lengths = _math._join(cx, *squared)
    cutoff = _maximum(cx, lengths)
    cx.issue('scale', cutoff, cutoff, (3 * 2.**-23)**2)
    rank = cx.temp(matrix.shape[0], 1, nl.int32)
    cx.issue('fill', rank, rank, 0)
    for value in squared:
        above = cx.binary('greater', value, cutoff)
        cx.issue('add', rank, rank, above)
        cx.release(above)
    _math._release(cx, work, *squared, lengths, cutoff)
    return rank


def emit(cx, model, constants):
    sums, count = _assemble(cx)
    moment = _math._join(cx, *(sums.cols(offset, 3) for offset in (0, 7, 14)))
    magnitude = cx.binary('abs', moment)
    maximum = _maximum(cx, magnitude)
    power = cx.binary('mask_bits', maximum, 0x7f800000)
    normal = cx.binary('ge', power, 2.**-126)
    safe = cx.select(normal, power, 2.**-126)
    scale = emit_recip(cx, safe, seed=lambda context, arg: context.binary('recip_exact', arg), steps=0)
    matrix = _scaled(cx, moment, scale)
    _math._release(cx, magnitude, maximum, power, normal, safe)
    rank = _rank(cx, matrix)
    full = cx.temp(moment.shape[0], 1, nl.int32)
    empty = cx.temp(moment.shape[0], 1, nl.int32)
    cx.issue('ge', full, rank, 3)
    cx.issue('lt', empty, rank, 1)
    rows = [matrix.cols(3 * axis, 3) for axis in range(3)]
    cofactors = [_math.emit_cross(cx, rows[head], rows[tail]) for head, tail in ((1, 2), (2, 0), (0, 1))]
    determinant = _math.emit_dot3(cx, rows[0], cofactors[0])
    factor = _inverse(cx, determinant, full)
    cx.issue('mul', factor, factor, scale)
    cofactor = _math._join(cx, *cofactors)
    adjugate = _math.emit_mat_t(cx, cofactor)
    inverse = _scaled(cx, adjugate, factor)
    correction = _masked(cx, inverse, full)
    _math._release(cx, matrix, *cofactors, determinant, factor, scale, cofactor, adjugate, inverse)
    raw = _math._join(cx, *(sums.cols(offset) for offset in (3, 10, 17)))
    gradient = _math.emit_mat_vec(cx, correction, raw)
    scalar_grad = _masked(cx, gradient, full)
    jacobian = _math._join(cx, *(sums.cols(offset, 3) for offset in (4, 11, 18)))
    solved = _math.emit_mat_mat(cx, correction, jacobian)
    transposed = _math.emit_mat_t(cx, solved)
    vector_grad = _masked(cx, transposed, full)
    _math._release(cx, sums, raw, jacobian, solved, transposed, gradient)
    outputs = moment, correction, count, rank, full, empty, scalar_grad, vector_grad
    cx.fields.update(zip(BINDING.writes, outputs, strict=True))


def build(nparticle, nslot, G=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and slot capacities')
    cx = _conv.Context(G)
    inputs = (cx.temp(nparticle, 3), cx.temp(nparticle, 1), cx.temp(nparticle, 1, nl.int32),
              cx.temp(nslot, 2, nl.int32), cx.temp(nslot, 1, nl.int32), cx.temp(nslot, 3),
              cx.temp(nparticle, 1), cx.temp(nparticle, 3))
    cx.fields.update(zip(BINDING.reads, inputs, strict=True))
    emit(cx, None, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    indices = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(inputs) + len(indices)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(pos, volume, valid, pair, pair_valid, grad_i, scalar, vector):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, volume, valid, pair, pair_valid, grad_i, scalar, vector)):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        results = []
        for idx in indices:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    types = (np.float32, np.float32, np.int32, np.int32, np.int32, np.float32, np.float32, np.float32)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def correct(pos, volume, valid, pair, pair_valid, grad_i, scalar, vector, *, G=1):
    """Validate array shapes and simulate physical batches with the reference return schema."""
    pos, pair = np.asarray(pos), np.asarray(pair)
    valid, pair_valid = np.asarray(valid, bool), np.asarray(pair_valid, bool)
    volume, grad_i, scalar, vector = (np.asarray(value, np.float32) for value in (volume, grad_i, scalar, vector))
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    if not volume.shape == valid.shape == scalar.shape == pos.shape[:2] or vector.shape != pos.shape:
        raise ValueError('particle fields must match pos')
    if (pair_valid.ndim != 2 or len(pair_valid) != len(pos) or pair.dtype.kind not in 'iu'
            or pair.shape != (*pair_valid.shape, 2) or grad_i.shape != (*pair_valid.shape, 3)):
        raise ValueError('inconsistent slot arrays')
    nenv, nparticle = valid.shape
    for left, right in pair[pair_valid]:
        if not (0 <= left < nparticle and 0 <= right < nparticle and left != right):
            raise ValueError('enabled pairs require distinct local particle IDs')
    outputs = {name: np.zeros((*valid.shape, *tail), dtype)
               for name, (tail, dtype) in zip(BINDING.writes, _OUTPUTS, strict=True)}
    if not nenv or not nparticle:
        return outputs
    if not pair_valid.shape[1]:
        pair_valid = np.zeros((nenv, 1), bool)
        pair = np.zeros((nenv, 1, 2), np.int32)
        grad_i = np.zeros((nenv, 1, 3), np.float32)
    data = SimpleNamespace(nenv=nenv, pos=pos, volume=volume, valid=valid, pair=pair, pair_valid=pair_valid,
                           grad_i=grad_i, scalar=scalar, vector=vector)
    kernel = build(nparticle, pair_valid.shape[1], G)
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        for target, result in zip(outputs.values(), kernel.simulate_batch(*args), strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            chunk[:] = result.reshape(width, *target.shape[1:])[:len(chunk)]
    return outputs
