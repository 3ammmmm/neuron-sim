"""Runtime SPH edges: gather a snapshot, reduce both ends, then transport fields."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_dot3, emit_mat_vec
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.sph.core.sph_density.kernel import _exact
from neuron_sim.sph.core.sph_force_accumulate import execute_ops
from neuron_sim.types import Binding

BINDING = Binding('sph_particle_shift',
                  ('pos', 'vel', 'mass', 'density', 'smoothing_length', 'strength', 'max_shift',
                   'valid', 'fixed', 'pair', 'pair_valid', 'surface_normal'),
                  ('concentration', 'gradient', 'shift', 'vel_gradient', 'density_gradient', 'pos', 'vel', 'density'))


def _snapshot(cx, pos, vel, mass, density, valid):
    state = _join(cx, pos, vel, density, mass)
    magnitude = cx.binary('abs', state)
    finite = cx.binary('lt', magnitude, float('inf'))
    active = cx.temp(*mass.shape)
    cx.issue('min_cols', active, finite)
    _release(cx, magnitude, finite)
    cx.issue('mul', active, active, valid)
    zero = cx.binary('fill', mass, 0.)
    for value in (mass, density):
        positive = cx.binary('greater', value, zero)
        cx.issue('mul', active, active, positive)
        cx.release(positive)
    cx.release(zero)
    for col in range(8):
        clean = cx.select(active, state.cols(col), 0.)
        cx.issue('copy', state.cols(col), clean)
        cx.release(clean)
    safe = cx.select(active, density, 1.)
    volume = emit_div(cx, state.cols(7), safe, seed=_exact, steps=0)
    cx.issue('copy', state.cols(7), volume)
    old = _join(cx, state, active)
    _release(cx, safe, volume, state)
    return old, active


def _route(cx, dest, source, ids, target, owner):
    cx.ops.append(('sph_match', owner.ref(), ids.ref(), target.ref()))
    cx.ops.append(('sph_select', dest.ref(), source.ref(), owner.ref()))
    cx.instructions['Vector'] += 2


def _edges(cx, old, ordinal, pair, enabled, peak, inverse):
    slots = pair.shape[0]
    owner = cx.temp(slots, 1, nl.int32)
    left, right = (cx.temp(slots, 9) for _ in range(2))
    for end, rows in enumerate((left, right)):
        cx.issue('fill', rows, rows, 0.)
        for index in range(old.shape[0]):
            _route(cx, rows, old.rows(index, 1), pair.cols(end), ordinal.rows(index, 1), owner)
    cx.release(owner)
    both = cx.binary('mul', left.cols(8), right.cols(8))
    cx.issue('mul', both, both, enabled)
    delta = cx.binary('sub', right.cols(0, 7), left.cols(0, 7))
    displacement = delta.cols(0, 3)
    distance2 = emit_dot3(cx, displacement, displacement)
    cx.issue('mul_rows', distance2, distance2, inverse)
    base = cx.binary('offset', distance2, -1.)
    cx.issue('neg', base, base)
    inside = cx.binary('lt', distance2, 1.)
    cx.issue('mul', both, both, inside)
    factor = cx.select(both, base, 0.)
    _release(cx, distance2, inside, both, base)
    weight = cx.binary('mul_rows', factor, peak)
    slope = cx.binary('scale', peak, 6.)
    cx.issue('mul', slope, slope, inverse)
    derivative = cx.binary('mul_rows', factor, slope)
    cx.issue('mul', derivative, derivative, factor)
    for _ in range(2):
        cx.issue('mul', weight, weight, factor)
    direction = _scale(cx, derivative, displacement)
    _release(cx, derivative, factor, slope)
    terms = []
    for neighbor in (right, left):
        volume = neighbor.cols(7)
        term = cx.temp(slots, 16)
        cx.issue('mul', term.cols(0), weight, volume)
        weighted = _scale(cx, volume, direction)
        for component in range(4):
            product = _scale(cx, delta.cols(3 + component), weighted)
            cx.issue('copy', term.cols(4 + 3 * component, 3), product)
            cx.release(product)
        cx.issue('copy' if neighbor is right else 'neg', term.cols(1, 3), weighted)
        cx.release(weighted)
        terms.append(term)
    _release(cx, left, right, delta, weight, direction)
    return terms


def _reduce(cx, old, pair, enabled, peak, inverse):
    count = old.shape[0]
    ordinal = cx.temp(count, 1, nl.int32)
    for index in range(count):
        row = ordinal.rows(index, 1)
        cx.issue('fill', row, row, index)
    terms = _edges(cx, old, ordinal, pair, enabled, peak, inverse)
    total = cx.temp(count, 16)
    cx.issue('fill', total, total, 0.)
    cx.issue('mul_rows', total.cols(0), old.cols(7), peak)
    owner = cx.temp(count, 1, nl.int32)
    update = cx.temp(count, 16)
    for slot in range(pair.shape[0]):
        for end, term in enumerate(terms):
            cx.issue('fill', update, update, 0.)
            _route(cx, update, term.rows(slot, 1), ordinal, pair.rows(slot, 1).cols(end), owner)
            cx.issue('add', total, total, update)
    _release(cx, ordinal, owner, update, *terms)
    return total


def _inverse_length(cx, vector):
    squared = emit_dot3(cx, vector, vector)
    zero = cx.binary('fill', squared, 0.)
    positive = cx.binary('greater', squared, zero)
    cx.release(zero)
    safe = cx.select(positive, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    _release(cx, safe, positive, squared)
    return inverse


def _shift(cx, gradient, mobile, normal, radius2, strength, limit):
    scale = cx.binary('mul', radius2, strength)
    cx.issue('neg', scale, scale)
    coefficient = cx.binary('mul_rows', mobile, scale)
    raw = _scale(cx, coefficient, gradient)
    _release(cx, coefficient, scale)
    inverse = _inverse_length(cx, normal)
    unit = _scale(cx, inverse, normal)
    cx.release(inverse)
    dot = emit_dot3(cx, raw, unit)
    outward = cx.binary('ge', dot, 0.)
    amount = cx.select(outward, dot, 0.)
    correction = _scale(cx, amount, unit)
    cx.issue('sub', raw, raw, correction)
    _release(cx, dot, outward, amount, correction, unit)
    inverse = _inverse_length(cx, raw)
    ratio = cx.binary('mul_rows', inverse, limit)
    clipped = cx.binary('lt', ratio, 1.)
    factor = cx.select(clipped, ratio, 1.)
    shift = _scale(cx, factor, raw)
    _release(cx, inverse, ratio, clipped, factor, raw)
    return shift


def emit(cx, model=None, constants=()):
    pos, vel, mass, density, radius, strength, limit, valid, fixed, pair, enabled, normal = (
        cx.fields[name] for name in BINDING.reads)
    old, active = _snapshot(cx, pos, vel, mass, density, valid)
    radius2 = cx.binary('mul', radius)
    radius3 = cx.binary('mul', radius2, radius)
    coefficient = cx.binary('fill', radius, 315 / (64 * pi))
    peak = emit_div(cx, coefficient, radius3, seed=_exact, steps=0)
    inverse = emit_recip(cx, radius2, seed=_exact, steps=0)
    _release(cx, coefficient, radius3)
    total = _reduce(cx, old, pair, enabled, peak, inverse)
    _release(cx, old, peak, inverse)
    concentration, gradient, jacobian, slope = (
        cx.binary('copy', total.cols(start, width)) for start, width in ((0, 1), (1, 3), (4, 9), (13, 3)))
    cx.release(total)
    clean = cx.binary('fill', normal, 0.)
    mobile = cx.binary('lt', fixed, 1.)
    cx.issue('mul', mobile, mobile, active)
    for axis in range(3):
        cx.issue('copy_if', clean.cols(axis), normal.cols(axis), mobile)
    shift = _shift(cx, gradient, mobile, clean, radius2, strength, limit)
    _release(cx, active, mobile, clean, radius2)
    magnitude = cx.binary('abs', shift)
    moving = cx.temp(*mass.shape)
    cx.issue('sum_cols', moving, magnitude)
    cx.release(magnitude)
    outputs = [concentration, gradient, shift, jacobian, slope]
    for state, change in ((pos, shift), (vel, emit_mat_vec(cx, jacobian, shift)),
                          (density, emit_dot3(cx, slope, shift))):
        result = cx.binary('copy', state)
        updated = cx.binary('add', state, change)
        for axis in range(result.shape[1]):
            cx.issue('copy_if', result.cols(axis), updated.cols(axis), moving)
        outputs.append(result)
        cx.release(updated)
        if change is not shift:
            cx.release(change)
    cx.release(moving)
    cx.fields.update(zip(BINDING.writes, outputs, strict=True))


def build(m=None, G=1, *, nparticle=1, nslot=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and slot capacities')
    if m is not None:
        return m.cache((__name__, G, nparticle, nslot), lambda: build(G=G, nparticle=nparticle, nslot=nslot))
    cx = _conv.Context(G)
    widths = (3, 3, 1, 1, 1, 1, 1, 1, 1, 2, 1, 3)
    rows = (nparticle,) * 4 + (1,) * 3 + (nparticle,) * 2 + (nslot,) * 2 + (nparticle,)
    types = (np.float32,) * 7 + (np.int32,) * 4 + (np.float32,)
    for name, count, width, dtype in zip(BINDING.reads, rows, widths, types, strict=True):
        cx.fields[name] = cx.temp(count, width, nl.int32 if dtype == np.int32 else nl.float32)
    emit(cx)
    indices = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(types) + len(indices)

    @nki.jit
    def kernel(pos, vel, mass, density, radius, strength, limit, valid, fixed, pair, enabled, normal):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, vel, mass, density, radius, strength, limit,
                                      valid, fixed, pair, enabled, normal)):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            result = nl.ndarray(shapes[idx], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            outputs.append(result)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def _pack(pos, vel, mass, density, smoothing_length, strength, max_shift, valid, fixed, pair, pair_valid,
          surface_normal):
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    data = SimpleNamespace(nenv=nenv, pos=pos, vel=np.asarray(vel, np.float32), mass=np.asarray(mass, np.float32),
                           density=np.asarray(density, np.float32), valid=np.asarray(valid, bool),
                           fixed=np.asarray(fixed, bool), surface_normal=np.asarray(surface_normal, np.float32),
                           pair=np.asarray(pair), pair_valid=np.asarray(pair_valid, bool))
    if not data.vel.shape == data.surface_normal.shape == pos.shape:
        raise ValueError('vector fields must match pos')
    if not data.mass.shape == data.density.shape == data.valid.shape == data.fixed.shape == pos.shape[:2]:
        raise ValueError('particle fields must match pos')
    for name, value in zip(BINDING.reads[4:7], (smoothing_length, strength, max_shift), strict=True):
        scalar = np.asarray(value, np.float32)
        if scalar.ndim or not np.isfinite(scalar) or scalar < 0 or (name == 'smoothing_length' and scalar == 0):
            raise ValueError(f'invalid {name}')
        setattr(data, name, np.broadcast_to(scalar, (nenv,)))
    if (data.pair_valid.ndim != 2 or len(data.pair_valid) != nenv or data.pair.dtype.kind not in 'iu'
            or data.pair.shape != (*data.pair_valid.shape, 2)):
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    for first, second in data.pair[data.pair_valid]:
        if not (0 <= first < count and 0 <= second < count and first != second):
            raise ValueError('enabled pairs require distinct local particle IDs')
    if not np.isfinite(data.surface_normal).all():
        mobile = data.valid & ~data.fixed & np.isfinite(pos).all(-1) & np.isfinite(data.vel).all(-1)
        for value in (data.mass, data.density):
            mobile &= np.isfinite(value) & (value > 0)
        if not np.isfinite(data.surface_normal[mobile]).all():
            raise ValueError('expected finite surface normals for mobile particles')
    if not data.pair.shape[1]:
        data.pair = np.zeros((nenv, 1, 2), np.int32)
        data.pair_valid = np.zeros((nenv, 1), bool)
    return data


def sph_particle_shift(pos, vel, mass, density, smoothing_length, strength, max_shift, valid, fixed, pair, pair_valid,
                       surface_normal, *, G=1):
    data = _pack(pos, vel, mass, density, smoothing_length, strength, max_shift, valid, fixed, pair, pair_valid,
                 surface_normal)
    tails = ((), (3,), (3,), (3, 3), (3,), (3,), (3,), ())
    result = {name: np.empty((*data.mass.shape, *tail), np.float32)
              for name, tail in zip(BINDING.writes, tails, strict=True)}
    if data.mass.size:
        leaf = build(G=G, nparticle=data.mass.shape[1], nslot=data.pair.shape[1])
        width = 128 * G
        for batch, args in enumerate(leaf.batches(data)):
            for target, output in zip(result.values(), leaf.simulate_batch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
    return result
