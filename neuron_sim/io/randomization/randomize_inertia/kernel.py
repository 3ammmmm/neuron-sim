"""Transactional float32 mass-distribution resets from immutable body tensors."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

_FIELDS = ('body_mass', 'body_ipos', 'body_inertia', 'reference_inertia')
_CURRENT = tuple('current_' + name for name in _FIELDS)
_TOL = 32 * float(np.finfo(np.float32).eps)
BINDING = Binding('randomize_inertia', (
    'base_mass', 'base_ipos', 'base_inertia', 'reference', 'mass_scale', 'shape_scale', 'com_offset', 'rotation',
    'selected', 'fixed', 'has_current', *_CURRENT), (*_FIELDS, 'bad'))


def _trace_minus(cx, tensor, factor):
    trace = cx.binary('add', tensor.cols(0), tensor.cols(4))
    cx.issue('add', trace, trace, tensor.cols(8))
    if factor != 1:
        cx.issue('scale', trace, trace, factor)
    result = cx.temp(*tensor.shape)
    cx.issue('fill', result, result, 0.)
    for col in (0, 4, 8):
        cx.issue('copy', result.cols(col), trace)
    cx.issue('sub', result, result, tensor)
    cx.release(trace)
    return result


def _shift(cx, mass, center, inertia, reference):
    delta = cx.binary('sub', center, reference)
    squared = _math.emit_dot3(cx, delta, delta)
    zero = cx.temp(*squared.shape)
    cx.issue('fill', zero, zero, 0.)
    result = cx.temp(*inertia.shape)
    for axis in range(3):
        for other in range(axis, 3):
            col = 3 * axis + other
            term = result.cols(col)
            cx.issue('mul', term, delta.cols(axis), delta.cols(other))
            cx.issue('sub', term, squared if axis == other else zero, term)
            cx.issue('mul', term, mass, term)
            if axis != other:
                mirror = 3 * other + axis
                cx.issue('add', result.cols(mirror), inertia.cols(mirror), term)
            cx.issue('add', term, inertia.cols(col), term)
    cx.release(delta)
    cx.release(squared)
    cx.release(zero)
    return result


def _transform(cx, moment, frame, scale, factor):
    transform = cx.temp(*frame.shape)
    for start in (0, 3, 6):
        cx.issue('mul', transform.cols(start, 3), frame.cols(start, 3), scale)
    left = _math.emit_mat_mat(cx, transform, moment)
    transpose = _math.emit_mat_t(cx, transform)
    cx.release(transform)
    second = _math.emit_mat_mat(cx, left, transpose)
    cx.release(left)
    cx.release(transpose)
    for col in range(9):
        cx.issue('mul', second.cols(col), second.cols(col), factor)
    cx.issue('scale', second, second, 0.5)
    transpose = _math.emit_mat_t(cx, second)
    cx.issue('add', second, second, transpose)
    cx.release(transpose)
    result = _trace_minus(cx, second, 1)
    cx.release(second)
    return result


def _all_cols(cx, values):
    result = cx.temp(values.shape[0], 1)
    cx.issue('min_cols', result, values)
    cx.release(values)
    return result


def _finite(cx, values):
    exponent = cx.binary('mask_bits', values, 0x7f800000)
    cx.issue('le', exponent, exponent, 2.**127)
    return _all_cols(cx, exponent)


def _max_abs(cx, values):
    magnitude = cx.binary('mask_bits', values, 0x7fffffff)
    cx.issue('neg', magnitude, magnitude)
    maximum = _all_cols(cx, magnitude)
    cx.issue('neg', maximum, maximum)
    return maximum


def _baseline_ok(cx, mass, tensor, moment, original):
    """Test positive semidefiniteness by pivoting on the largest diagonal of M + bound I."""
    valid = _finite(cx, original)
    magnitude = _max_abs(cx, tensor)
    bound = cx.binary('scale', magnitude, _TOL)
    transpose = _math.emit_mat_t(cx, tensor)
    cx.issue('sub', transpose, transpose, tensor)
    skew = _max_abs(cx, transpose)
    cx.release(transpose)
    cx.issue('greater', skew, skew, bound)
    cx.issue('lt', skew, skew, 1.)
    cx.issue('mul', valid, valid, skew)
    cx.release(skew)
    zero = cx.binary('le', mass, 0.)
    cx.issue('mul', zero, zero, magnitude)
    cx.issue('le', zero, zero, 0.)
    cx.issue('mul', valid, valid, zero)
    cx.release(zero)
    nonnegative = cx.binary('ge', mass, 0.)
    cx.issue('mul', valid, valid, nonnegative)
    cx.release(nonnegative)

    diagonal = [cx.binary('add', moment.cols(col), bound) for col in (0, 4, 8)]
    cx.release(bound)
    off = [moment.cols(col) for col in (7, 6, 3)]
    packed = [cx.binary('copy', tile) for tile in (*diagonal, *off)]
    for pivot in (1, 2):
        larger = cx.binary('greater', diagonal[pivot], packed[0])
        for index in range(3):
            source = (pivot + index) % 3
            cx.issue('copy_if', packed[index], diagonal[source], larger)
            cx.issue('copy_if', packed[index + 3], off[source], larger)
        cx.release(larger)
    for tile in diagonal:
        cx.release(tile)
    pivot, middle, last, cross, lower, upper = packed
    positive = cx.binary('ge', pivot, 0.)
    cx.issue('mul', valid, valid, positive)
    cx.release(positive)
    nonzero = cx.binary('ge', magnitude, 2.**-126)
    inverse = emit_recip_or(cx, magnitude, nonzero, 1.)
    cx.release(nonzero)
    cx.release(magnitude)
    for tile in packed:
        cx.issue('mul', tile, tile, inverse)
    cx.release(inverse)
    for target, left, right in ((middle, upper, upper), (last, lower, lower), (cross, upper, lower)):
        cx.issue('mul', target, target, pivot)
        product = cx.binary('mul', left, right)
        cx.issue('sub', target, target, product)
        cx.release(product)
    cx.issue('mul', pivot, middle, last)
    cx.issue('mul', cross, cross, cross)
    cx.issue('sub', pivot, pivot, cross)
    for tile in (middle, last, pivot):
        cx.issue('ge', tile, tile, 0.)
        cx.issue('mul', valid, valid, tile)
    for tile in packed:
        cx.release(tile)
    return _row_valid(cx, valid)


def _rotation_ok(cx, frame):
    transpose = _math.emit_mat_t(cx, frame)
    gram = _math.emit_mat_mat(cx, transpose, frame)
    cx.release(transpose)
    for col in (0, 4, 8):
        cx.issue('offset', gram.cols(col), gram.cols(col), -1.)
    cx.issue('mask_bits', gram, gram, 0x7fffffff)
    cx.issue('le', gram, gram, _TOL)
    valid = _all_cols(cx, gram)
    cross = _math.emit_cross(cx, frame.cols(0, 3), frame.cols(3, 3))
    det = _math.emit_dot3(cx, cross, frame.cols(6, 3))
    cx.release(cross)
    cx.issue('le', det, det, 0.)
    cx.issue('lt', det, det, 1.)
    cx.issue('mul', valid, valid, det)
    cx.release(det)
    return valid


def _row_valid(cx, valid):
    result = cx.temp(1, 1)
    cx.ops.append(('all_bodies', result.ref(), valid.ref(), None))
    cx.instructions['Vector'] += 1
    cx.release(valid)
    return result


def emit(cx):
    """Borrow runtime input slots; return parameter, bad and baseline-check tiles."""
    base, center, tensor, ref, factor, scale, offset, frame, selected, fixed, previous, *current = (
        cx.fields[name] for name in BINDING.reads)
    original = _shift(cx, base, center, tensor, ref)
    moment = _trace_minus(cx, tensor, 0.5)
    baseline_ok = _baseline_ok(cx, base, tensor, moment, original)
    mass = cx.binary('mul', base, factor)
    com = cx.binary('add', center, offset)
    inertia = _transform(cx, moment, frame, scale, factor)
    cx.release(moment)
    shifted = _shift(cx, mass, com, inertia, ref)
    updates = (mass, com, inertia, shifted)

    valid = _rotation_ok(cx, frame)
    for value in updates:
        finite = _finite(cx, value)
        cx.issue('mul', valid, valid, finite)
        cx.release(finite)
    for value in (scale, mass):
        positive = cx.binary('le', value, 0.)
        cx.issue('lt', positive, positive, 1.)
        positive = _all_cols(cx, positive)
        cx.issue('mul', valid, valid, positive)
        cx.release(positive)

    active = cx.binary('le', base, 0.)
    cx.issue('lt', active, active, 1.)
    movable = cx.binary('copy', fixed)
    cx.issue('lt', movable, movable, 1.)
    cx.issue('mul', active, active, movable)
    cx.release(movable)
    enabled = cx.binary('copy', selected)
    cx.issue('mul_rows', active, active, enabled)
    cx.release(enabled)
    eligible = cx.select(active, valid, 1.)
    cx.release(valid)
    accept = _row_valid(cx, eligible)
    bad = cx.temp(1, 1, nl.int32)
    cx.issue('lt', bad, accept, 1.)
    cx.issue('mul_rows', active, active, accept)
    cx.release(accept)

    outputs = []
    for baseline, old, update in zip((base, center, tensor, original), current, updates, strict=True):
        result = original if baseline is original else cx.binary('copy', baseline)
        for col in range(update.shape[1]):
            cx.issue('copy_if', result.cols(col), old.cols(col), previous)
            cx.issue('copy_if', result.cols(col), update.cols(col), active)
        cx.release(update)
        outputs.append(result)
    cx.release(active)
    return (*outputs, bad, baseline_ok)


def execute_ops(slots, ops):
    for op in ops:
        if op[0] == 'all_bodies':
            nisa.tensor_reduce(dst=slots[op[1][0]], data=slots[op[2][0]], op=nl.min, axis=(2, 3))
        else:
            _conv.execute_ops(slots, (op,))


def build(m=None, G=1, *, nbody=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nbody=m.nbody))
    if not nbody or nbody < 0:
        raise ValueError('positive nbody required')
    cx = _conv.Context(G)
    widths = (1, 3, 9, 3, 1, 3, 3, 9, 1, 1, 1, 1, 3, 9, 9)
    for name, width in zip(BINDING.reads, widths, strict=True):
        dtype = nl.int32 if name in ('selected', 'fixed', 'has_current') else nl.float32
        cx.fields[name] = cx.temp(1 if name == 'selected' else nbody, width, dtype)
    outputs = tuple(tile.slot for tile in emit(cx))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(widths) + len(outputs)

    @nki.jit
    def kernel(base_mass, base_ipos, base_inertia, reference, mass_scale, shape_scale, com_offset, rotation,
               selected, fixed, has_current, current_body_mass, current_body_ipos, current_body_inertia,
               current_reference_inertia):
        args = (base_mass, base_ipos, base_inertia, reference, mass_scale, shape_scale, com_offset, rotation,
                selected, fixed, has_current, current_body_mass, current_body_ipos, current_body_inertia,
                current_reference_inertia)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        results = []
        for slot in outputs:
            dest = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[slot])
            results.append(dest)
        return tuple(results)

    inputs = tuple(np.dtype(dtype).type for dtype in types[:len(widths)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:len(widths)], inputs, output_names=(*BINDING.writes, 'baseline_ok'))


def randomize_inertia(body_mass, body_ipos, body_inertia, *, mass_scale, shape_scale, com_offset, rotation,
                      reference, selected, fixed=None, current=None, G=1):
    """Simulate the array interface. Shared validation never supplies computed tensors to the kernel."""
    nenv, nbody = len(selected), len(body_mass)
    batch = (nenv, nbody)
    if fixed is None:
        fixed = np.zeros(nbody, bool)
    if selected.dtype != bool or selected.shape != (nenv,) or fixed.dtype != bool or fixed.shape != (nbody,):
        raise ValueError('expected boolean environment and body masks')
    if body_mass.dtype != np.float32:
        raise TypeError('expected float32')

    def check(value, shape):
        if value.dtype != np.float32 or value.shape != shape:
            raise ValueError(f'expected float32 array of shape {shape}')

    shared = (body_mass, body_ipos, body_inertia, reference)
    for value, tail in zip(shared, ((), (3,), (3, 3), (3,)), strict=True):
        check(value, (nbody, *tail))
        if not np.isfinite(value).all():
            raise ValueError('invalid baseline mass parameters')
    samples = (mass_scale, shape_scale, com_offset, rotation)
    for value, tail in zip(samples, ((), (3,), (3,), (3, 3)), strict=True):
        check(value, (*batch, *tail))
    bases = [np.broadcast_to(value, (nenv, *value.shape)) for value in shared]
    templates = (*bases[:3], bases[2])
    old = templates if current is None else tuple(current[name] for name in _FIELDS)
    result = {}
    for name, value, base in zip(_FIELDS, old, templates, strict=True):
        check(value, base.shape)
        result[name] = np.empty(base.shape, np.float32)
    bad = np.empty(nenv, bool)
    if not nenv or not nbody:
        return result, np.zeros(nenv, bool)
    inputs = (*bases, *samples, selected, np.broadcast_to(fixed, batch), np.full(batch, current is not None), *old)
    data = SimpleNamespace(nenv=nenv, **dict(zip(BINDING.reads, inputs, strict=True)))
    program = build(G=G, nbody=nbody)
    for index, args in enumerate(program.batches(data)):
        start = index * 128 * G
        end = min(nenv, start + 128 * G)
        *values, rejected, baseline_ok = program.simulate_batch(*args)
        if not baseline_ok.all():
            raise ValueError('unrealizable or invalid baseline mass parameters')
        bad[start:end] = rejected.ravel()[:end - start]
        for dest, value in zip(result.values(), values, strict=True):
            dest[start:end] = value.reshape(128 * G, *dest.shape[1:])[:end - start]
    return result, bad
