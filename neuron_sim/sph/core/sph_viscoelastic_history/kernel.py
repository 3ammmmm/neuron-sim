"""Resident SPH velocity reconstruction, polymer transport and stress feedback."""

from math import isfinite
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import (
    _join,
    _release,
    _scale,
    emit_cross,
    emit_dot3,
    emit_mat_mat,
    emit_mat_t,
    emit_mat_vec,
)
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.sph.core.sph_force_accumulate import execute_ops
from neuron_sim.sph.transport.sph_tensor_conduction.kernel import _gather, _inverse, _require, _route
from neuron_sim.types import Binding

BINDING = Binding('sph_viscoelastic_history',
                  ('pos', 'vel', 'mass', 'density', 'valid', 'pair', 'pair_valid', 'grad_i', 'conformation',
                   'history_material', 'material', 'modulus', 'relaxation_time', 'dt'),
                  ('gradient', 'conformation', 'history_material', 'stress', 'pair_force', 'force', 'vel'))
_INTEGER = ('valid', 'pair', 'pair_valid', 'history_material', 'material')
_EDGE = ('pair', 'pair_valid', 'grad_i')
_DIAGONAL = (0, 4, 8)


def _finite(cx, mask, value):
    magnitude = cx.binary('mask_bits', value, 0x7fffffff)
    _require(cx, mask, cx.binary('lt', magnitude, float('inf')))
    cx.release(magnitude)


def _replace(cx, dest, source, mask):
    for col in range(dest.shape[1]):
        cx.issue('copy_if', dest.cols(col), source.cols(col), mask)


def _scatter(cx, ordinal, contributions):
    pair = cx.fields['pair']
    owner = cx.temp(*ordinal.shape, nl.int32)
    term = cx.temp(ordinal.shape[0], contributions[0].shape[1])
    result = cx.binary('fill', term, 0.)
    for slot in range(pair.shape[0]):
        for end, source in enumerate(contributions):
            cx.issue('fill', term, term, 0.)
            _route(cx, owner, ordinal, pair.rows(slot, 1).cols(end), term, source.rows(slot, 1))
            cx.issue('add', result, result, term)
    _release(cx, owner, term)
    return result


def _norm_squared(cx, matrix):
    squares = cx.binary('mul', matrix)
    result = cx.temp(matrix.shape[0], 1)
    cx.issue('sum_cols', result, squares)
    cx.release(squares)
    return result


def _large_root(cx, total, product):
    """Larger root of t² - total*t + product, clamping coincident roots."""
    square = cx.binary('mul', total)
    delta = cx.binary('scale', product, 4.)
    cx.issue('sub', delta, square, delta)
    zero = cx.binary('fill', total, 0.)
    positive = cx.binary('greater', delta, zero)
    safe = cx.select(positive, delta, 1.)
    inverse = emit_rsqrt(cx, safe, seed=lambda context, tile: context.binary('rsqrt_exact', tile), steps=0)
    cx.issue('mul', inverse, inverse, safe)
    cx.issue('copy_if', zero, inverse, positive)
    cx.issue('add', zero, zero, total)
    cx.issue('scale', zero, zero, .5)
    _release(cx, square, delta, positive, safe, inverse)
    return zero


def _solve(cx, sums):
    """Rows contain [moment | velocity RHS]. Solve by the transposed cofactor matrix."""
    moment = _join(cx, *(sums.cols(6 * row, 3) for row in range(3)))
    magnitude = cx.binary('abs', moment)
    cx.issue('neg', magnitude, magnitude)
    largest = cx.temp(moment.shape[0], 1)
    cx.issue('min_cols', largest, magnitude)
    cx.issue('mask_bits', largest, largest, 0x7f800000)
    nonzero = cx.binary('ge', largest, 2.**-126)
    safe_scale = cx.select(nonzero, largest, 1.)
    factor = _inverse(cx, safe_scale)
    normalized = _scale(cx, factor, sums)
    _release(cx, moment, magnitude, largest, nonzero, safe_scale, factor)
    rows = [normalized.cols(6 * row, 3) for row in range(3)]
    columns = [emit_cross(cx, rows[row - 2], rows[row - 1]) for row in range(3)]
    determinant = emit_dot3(cx, rows[0], columns[0])
    cofactor = _join(cx, *columns)
    moment = _join(cx, *rows)
    _release(cx, *columns)
    size = _norm_squared(cx, moment)
    adj_size = _norm_squared(cx, cofactor)
    squared = cx.binary('mul', determinant)
    largest_sq = _large_root(cx, size, adj_size)
    adj_product = cx.binary('mul', size, squared)
    largest_adj_sq = _large_root(cx, adj_size, adj_product)
    cutoff = cx.binary('mul', largest_sq, largest_adj_sq)
    cx.issue('scale', cutoff, cutoff, (3 * 2.**-23)**2)
    full = cx.binary('greater', squared, cutoff)
    _release(cx, largest_sq, adj_product, largest_adj_sq, cutoff)
    safe = cx.select(full, determinant, 1.)
    reciprocal = _inverse(cx, safe)
    inverse_t = _scale(cx, reciprocal, cofactor)
    _release(cx, moment, cofactor, determinant, squared, size, adj_size, safe, reciprocal)
    rhs = _join(cx, *(normalized.cols(6 * row + 3, 3) for row in range(3)))
    cx.release(normalized)
    transposed = emit_mat_t(cx, rhs)
    solution = emit_mat_mat(cx, transposed, inverse_t)
    gradient = cx.binary('fill', solution, 0.)
    _replace(cx, gradient, solution, full)
    _release(cx, rhs, transposed, inverse_t, solution, full)
    return gradient


def _reconstruct(cx, ordinal, active, mass, density):
    fields = cx.fields
    inverse = _inverse(cx, density)
    volume = cx.binary('mul', mass, inverse)
    record = _join(cx, fields['pos'], fields['vel'], volume, active)
    left, right = (_gather(cx, record, fields['pair'].cols(end), ordinal) for end in range(2))
    _release(cx, record, inverse, volume)
    enabled = cx.binary('copy', fields['pair_valid'])
    _finite(cx, enabled, fields['grad_i'])
    for endpoint in (left, right):
        cx.issue('mul', enabled, enabled, endpoint.cols(7))
    delta = cx.binary('sub', right.cols(0, 6), left.cols(0, 6))
    terms = []
    for other in (right, left):
        weights = _scale(cx, other.cols(6), fields['grad_i'])
        blocks = [_scale(cx, weights.cols(axis), delta) for axis in range(3)]
        outer = _join(cx, *blocks)
        clean = cx.binary('fill', outer, 0.)
        _replace(cx, clean, outer, enabled)
        terms.append(clean)
        _release(cx, weights, outer, *blocks)
    sums = _scatter(cx, ordinal, terms)
    _release(cx, left, right, delta, *terms)
    gradient = _solve(cx, sums)
    cx.release(sums)
    return gradient, enabled


def _scaling(cx, negative_norm):
    masks = [cx.binary('lt', negative_norm, -0.5 * 2**level) for level in range(8)]
    factor = cx.binary('fill', negative_norm, 1.)
    for level, mask in enumerate(masks):
        value = cx.binary('fill', factor, 0.5**(level + 1))
        cx.issue('copy_if', factor, value, mask)
        cx.release(value)
    return factor, masks


def _decay(cx, exponent):
    tail = cx.binary('lt', exponent, -128.)
    zero = cx.binary('fill', exponent, 0.)
    cx.issue('copy_if', exponent, zero, tail)
    factor, masks = _scaling(cx, exponent)
    scaled = cx.binary('mul', exponent, factor)
    result = cx.binary('fill', scaled, 1.)
    for order in range(9, 0, -1):
        cx.issue('mul', result, result, scaled)
        cx.issue('scale', result, result, 1 / order)
        cx.issue('offset', result, result, 1.)
    for mask in masks:
        square = cx.binary('mul', result)
        cx.issue('copy_if', result, square, mask)
        _release(cx, mask, square)
    cx.issue('copy_if', result, zero, tail)
    _release(cx, tail, zero, factor, scaled)
    return result


def _flow(cx, gradient, identity):
    step = cx.binary('fill', gradient.cols(0), 1.)
    cx.issue('mul_rows', step, step, cx.fields['dt'])
    increment = _scale(cx, step, gradient)
    cx.release(step)
    absolute = cx.binary('abs', increment)
    norms = cx.temp(gradient.shape[0], 3)
    for row in range(3):
        cx.issue('sum_cols', norms.cols(row), absolute.cols(row * 3, 3))
    cx.issue('neg', norms, norms)
    norm = cx.temp(gradient.shape[0], 1)
    cx.issue('min_cols', norm, norms)
    _release(cx, absolute, norms)
    factor, masks = _scaling(cx, norm)
    scaled = _scale(cx, factor, increment)
    _release(cx, norm, factor, increment)
    flow = cx.binary('scale', scaled, 1 / 9)
    cx.issue('add', flow, identity, flow)
    for order in range(8, 0, -1):
        product = emit_mat_mat(cx, scaled, flow)
        cx.issue('scale', product, product, 1 / order)
        cx.issue('add', flow, identity, product)
        cx.release(product)
    for mask in masks:
        square = emit_mat_mat(cx, flow, flow)
        _replace(cx, flow, square, mask)
        _release(cx, square, mask)
    cx.release(scaled)
    return flow


def _transport(cx, gradient, active):
    fields = cx.fields
    identity = cx.binary('fill', gradient, 0.)
    for col in _DIAGONAL:
        cx.issue('fill', identity.cols(col), identity.cols(col), 1.)
    difference = cx.temp(*active.shape, nl.int32)
    cx.ops.append(('id_xor', difference.ref(), fields['material'].ref(), fields['history_material'].ref()))
    cx.instructions['Vector'] += 1
    carry = cx.binary('le', difference, 0)
    _require(cx, carry, cx.binary('ge', difference, 0))
    cx.release(difference)
    cx.issue('mul', carry, carry, active)
    old = cx.binary('copy', identity)
    _replace(cx, old, fields['conformation'], carry)
    cx.release(carry)
    flow = _flow(cx, gradient, identity)
    product = emit_mat_mat(cx, flow, old)
    transpose = emit_mat_t(cx, flow)
    transported = emit_mat_mat(cx, product, transpose)
    _release(cx, flow, old, product, transpose)
    tau = cx.select(active, fields['relaxation_time'], 1.)
    exponent = _inverse(cx, tau)
    cx.issue('mul_rows', exponent, exponent, fields['dt'])
    cx.issue('neg', exponent, exponent)
    decay = _decay(cx, exponent)
    relaxed = _scale(cx, decay, transported)
    remainder = cx.binary('fill', decay, 1.)
    cx.issue('sub', remainder, remainder, decay)
    for col in _DIAGONAL:
        cx.issue('add', relaxed.cols(col), relaxed.cols(col), remainder)
    symmetric = emit_mat_t(cx, relaxed)
    cx.issue('add', symmetric, symmetric, relaxed)
    cx.issue('scale', symmetric, symmetric, .5)
    updated = cx.binary('copy', identity)
    _replace(cx, updated, symmetric, active)
    _release(cx, tau, exponent, decay, remainder, transported, relaxed, symmetric)
    extra = cx.binary('sub', updated, identity)
    mean = cx.binary('add', extra.cols(0), extra.cols(4))
    cx.issue('add', mean, mean, extra.cols(8))
    cx.issue('scale', mean, mean, 1 / 3)
    for col in _DIAGONAL:
        cx.issue('sub', extra.cols(col), extra.cols(col), mean)
    modulus = cx.select(active, fields['modulus'], 0.)
    stress = _scale(cx, modulus, extra)
    _release(cx, modulus, mean, extra, identity)
    return updated, stress


def _feedback(cx, ordinal, enabled, mass, density, stress):
    fields = cx.fields
    squared = cx.binary('mul', density)
    inverse = _inverse(cx, squared)
    weighted = _scale(cx, inverse, stress)
    record = _join(cx, weighted, mass)
    left, right = (_gather(cx, record, fields['pair'].cols(end), ordinal) for end in range(2))
    _release(cx, squared, inverse, weighted, record)
    combined = cx.binary('add', left.cols(0, 9), right.cols(0, 9))
    projection = emit_mat_vec(cx, combined, fields['grad_i'])
    masses = cx.binary('mul', left.cols(9), right.cols(9))
    first = _scale(cx, masses, projection)
    second = cx.binary('neg', first)
    edges = cx.temp(first.shape[0], 6)
    cx.issue('fill', edges, edges, 0.)
    for end, source in enumerate((first, second)):
        _replace(cx, edges.cols(end * 3, 3), source, enabled)
    _release(cx, left, right, combined, projection, masses, first, second)
    force = _scatter(cx, ordinal, (edges.cols(0, 3), edges.cols(3, 3)))
    step = _inverse(cx, mass)
    cx.issue('mul_rows', step, step, fields['dt'])
    change = _scale(cx, step, force)
    cx.issue('add', change, fields['vel'], change)
    magnitude = cx.binary('abs', force)
    total = cx.temp(*step.shape)
    cx.issue('sum_cols', total, magnitude)
    zero = cx.binary('fill', step, 0.)
    moving = cx.binary('greater', total, zero)
    _require(cx, moving, cx.binary('greater', step, zero))
    velocity = cx.binary('copy', fields['vel'])
    _replace(cx, velocity, change, moving)
    _release(cx, step, change, magnitude, total, zero, moving)
    return edges, force, velocity


def emit(cx, model=None, constants=()):
    fields = cx.fields
    active = cx.binary('copy', fields['valid'])
    zero = cx.binary('fill', active, 0.)
    for name in ('pos', 'vel', 'mass', 'density'):
        _finite(cx, active, fields[name])
    for name in ('mass', 'density'):
        _require(cx, active, cx.binary('greater', fields[name], zero))
    _require(cx, active, cx.binary('ge', fields['material'], 0))
    history = cx.temp(*active.shape, nl.int32)
    cx.issue('fill', history, history, -1)
    cx.issue('copy_if', history, fields['material'], active)
    mass = cx.select(active, fields['mass'], 1.)
    density = cx.select(active, fields['density'], 1.)
    ordinal = cx.temp(*active.shape, nl.int32)
    for particle in range(active.shape[0]):
        row = ordinal.rows(particle, 1)
        cx.issue('fill', row, row, particle)
    gradient, enabled = _reconstruct(cx, ordinal, active, mass, density)
    updated, stress = _transport(cx, gradient, active)
    edges, force, velocity = _feedback(cx, ordinal, enabled, mass, density, stress)
    _release(cx, zero, active, ordinal, enabled, mass, density)
    return gradient, updated, history, stress, edges, force, velocity


def build(nparticle, nslot, G=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and slot capacities')
    cx = _conv.Context(G)
    widths = (3, 3, 1, 1, 1, 2, 1, 3, 9, 1, 1, 1, 1, 1)
    for name, width in zip(BINDING.reads, widths, strict=True):
        rows = nslot if name in _EDGE else (1 if name == 'dt' else nparticle)
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in _INTEGER else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(widths) + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, density, valid, pair, pair_valid, grad_i, conformation, history_material,
               material, modulus, relaxation_time, dt):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, vel, mass, density, valid, pair, pair_valid, grad_i, conformation,
                                      history_material, material, modulus, relaxation_time, dt)):
            nisa.dma_copy(dst=slots[idx], src=source)
        for op, dest, left, right in ops:
            if op == 'id_xor':
                nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                                   data2=_conv._view(slots, right), op=nl.bitwise_xor, engine=nisa.vector_engine)
            else:
                execute_ops(slots, ((op, dest, left, right),))
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    inputs = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], inputs)


def _validate_tensor(tensor):
    if not np.isfinite(tensor).all() or not np.array_equal(tensor, tensor.T):
        raise ValueError('expected finite symmetric conformation')
    xx, xy, xz, _, yy, yz, _, _, zz = map(float, tensor.flat)
    minor = xx * yy - xy * xy
    if xx <= 0 or minor <= 0 or minor * zz + 2 * xy * yz * xz <= xx * yz * yz + yy * xz * xz:
        raise ValueError('expected positive definite conformation')


def _pack(pos, vel, mass, density, valid, pair, pair_valid, grad_i, conformation, history_material,
          material, modulus, relaxation_time, dt):
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    shape = pos.shape[:2]
    nenv, count = shape
    data = SimpleNamespace(nenv=nenv, pos=pos, vel=np.asarray(vel, np.float32), mass=np.asarray(mass, np.float32),
                           density=np.asarray(density, np.float32), valid=np.asarray(valid, bool),
                           pair=np.asarray(pair),
                           pair_valid=np.asarray(pair_valid, bool), grad_i=np.asarray(grad_i, np.float32),
                           conformation=np.asarray(conformation, np.float32), material=np.asarray(material),
                           history_material=np.asarray(history_material))
    if data.vel.shape != pos.shape or data.conformation.shape != (*shape, 3, 3):
        raise ValueError('expected matching velocity and conformation fields')
    for name in ('mass', 'density', 'valid', 'material', 'history_material'):
        if getattr(data, name).shape != shape:
            raise ValueError(f'{name} must match pos')
    for ids in (data.material, data.history_material):
        if ids.dtype.kind != 'i' or any(not -2**31 <= int(value) < 2**31 for value in ids.flat):
            raise ValueError('expected signed int32-compatible material IDs')
    enabled = data.pair_valid
    if (enabled.ndim != 2 or len(enabled) != nenv or data.pair.shape != (*enabled.shape, 2)
            or data.pair.dtype.kind not in 'iu' or data.grad_i.shape != (*enabled.shape, 3)):
        raise ValueError('expected matching integer pairs, pair_valid and grad_i')
    for first, second in data.pair[enabled]:
        if not (0 <= first < count and 0 <= second < count and first != second):
            raise ValueError('enabled pairs require distinct local particle IDs')
    step = np.asarray(dt, np.float32)
    if step.shape not in ((), (nenv,)) or not all(isfinite(value) and value >= 0 for value in step.flat):
        raise ValueError('expected finite nonnegative scalar or per-environment dt')
    data.dt = np.broadcast_to(step, (nenv,))
    for name, value in (('modulus', modulus), ('relaxation_time', relaxation_time)):
        field = np.asarray(value, np.float32)
        if field.shape not in ((), shape):
            raise ValueError('expected scalar or per-particle material parameter')
        setattr(data, name, np.broadcast_to(field, shape))
    for env, particle in zip(*np.nonzero(data.valid), strict=True):
        index = env, particle
        if (data.material[index] < 0 or not np.isfinite(data.pos[index]).all()
                or not np.isfinite(data.vel[index]).all()
                or not all(isfinite(value) and value > 0 for value in (data.mass[index], data.density[index]))):
            continue
        stiffness, tau = data.modulus[index], data.relaxation_time[index]
        if not (isfinite(stiffness) and stiffness >= 0 and isfinite(tau) and tau > 0):
            raise ValueError('expected finite nonnegative modulus and positive relaxation time')
        if data.material[index] == data.history_material[index]:
            _validate_tensor(data.conformation[index])
    slots = enabled.shape[1]
    for name in BINDING.reads[:-1]:
        field = getattr(data, name)
        if not field.shape[1]:
            setattr(data, name, np.zeros((nenv, 1, *field.shape[2:]), field.dtype))
    return data, count, slots


def run_frame(kernel, data, count, slots, launch):
    """Launch a built kernel on physical batches, trimming only padding."""
    tails = ((count, 3, 3), (count, 3, 3), (count,), (count, 3, 3), (slots, 2, 3), (count, 3), (count, 3))
    result = {name: np.empty((data.nenv, *tail), np.int32 if name == 'history_material' else np.float32)
              for name, tail in zip(kernel.writes, tails, strict=True)}
    width = 128 * kernel.G
    for batch, args in enumerate(kernel.batches(data)):
        start = batch * width
        size = min(width, data.nenv - start)
        for field, output in zip(result.values(), launch(*args), strict=True):
            field[start:start + size] = output.reshape(width, -1, *field.shape[2:])[:size, :field.shape[1]]
    for tensor in result['conformation'].reshape(-1, 3, 3):
        _validate_tensor(tensor)
    return result


def sph_viscoelastic_history(pos, vel, mass, density, valid, pair, pair_valid, grad_i, conformation,
                             history_material, material, modulus, relaxation_time, dt, *, G=1):
    data, count, slots = _pack(pos, vel, mass, density, valid, pair, pair_valid, grad_i, conformation,
                               history_material, material, modulus, relaxation_time, dt)
    kernel = build(max(1, count), max(1, slots), G)
    return run_frame(kernel, data, count, slots, kernel.simulate_batch)
