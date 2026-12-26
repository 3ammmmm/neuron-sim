"""Fused SPH confinement on runtime undirected pair slots."""

from math import isfinite, pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.sph.core.sph_force_accumulate import execute_ops
from neuron_sim.types import Binding

BINDING = Binding('sph_vorticity', ('pos', 'vel', 'mass', 'density', 'smoothing_length', 'epsilon', 'dt',
                                    'valid', 'fixed', 'pair', 'pair_valid'),
                  ('curl', 'gradient', 'acceleration', 'correction', 'vel'))


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _particles(cx):
    fields = cx.fields
    active = cx.binary('copy', fields['valid'])
    zero = cx.binary('fill', active, 0.)
    for name in ('mass', 'density', 'pos', 'vel'):
        src = fields[name]
        finite = cx.binary('abs', src)
        cx.issue('lt', finite, finite, float('inf'))
        if src.shape[1] == 3:
            good = cx.temp(src.shape[0], 1)
            cx.issue('min_cols', good, finite)
        else:
            good = cx.binary('greater', src, zero)
            cx.issue('mul', good, good, finite)
        cx.issue('mul', active, active, good)
        _release(cx, finite, good)
    mass = cx.select(active, fields['mass'], 0.)
    density = cx.select(active, fields['density'], 1.)
    volume = emit_div(cx, mass, density, seed=_exact, steps=0)
    _release(cx, zero, mass, density)
    return active, volume


def _pair_op(cx, op, dst, src, mask):
    cx.ops.append((op, dst.ref(), src.ref(), mask.ref()))
    cx.instructions['Vector'] += 1


def _masked_vector(cx, mask, vector):
    result = cx.binary('fill', vector, 0.)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _gather(cx, ordinal, end, *sources, active=None):
    ids = cx.fields['pair'].cols(end)
    match = cx.temp(*ids.shape, nl.int32)
    outputs = [cx.temp(ids.shape[0], src.shape[1]) for src in sources]
    for dst in outputs:
        cx.issue('fill', dst, dst, 0.)
    for particle in range(ordinal.shape[0]):
        _pair_op(cx, 'sph_match', match, ids, ordinal.rows(particle, 1))
        if active is not None:
            cx.issue('mul_rows', match, match, active.rows(particle, 1))
        for dst, src in zip(outputs, sources, strict=True):
            _pair_op(cx, 'sph_select', dst, src.rows(particle, 1), match)
    cx.release(match)
    return outputs


def _scatter(cx, ordinal, contributions):
    pair = cx.fields['pair']
    result = cx.temp(ordinal.shape[0], 3)
    cx.issue('fill', result, result, 0.)
    match = cx.temp(*ordinal.shape, nl.int32)
    term = cx.temp(*result.shape)
    for slot in range(pair.shape[0]):
        for end, source in enumerate(contributions):
            _pair_op(cx, 'sph_match', match, ordinal, pair.rows(slot, 1).cols(end))
            cx.issue('fill', term, term, 0.)
            _pair_op(cx, 'sph_select', term, source.rows(slot, 1), match)
            cx.issue('add', result, result, term)
    _release(cx, match, term, *contributions)
    return result


def _weights(cx, ordinal):
    fields = cx.fields
    active, volume = _particles(cx)
    left, right = [_gather(cx, ordinal, end, fields['pos'], fields['vel'], active, volume, active=active)
                   for end in range(2)]
    _release(cx, active, volume)
    enabled = cx.binary('mul', left[2], right[2])
    enabled_pair = cx.select(fields['pair_valid'], enabled, 0.)
    _release(cx, enabled, left[2], right[2])
    delta = cx.binary('sub', right[0], left[0])
    relative = cx.binary('sub', right[1], left[1])
    _release(cx, *left[:2], *right[:2])
    squared = emit_dot3(cx, delta, delta)
    radius = fields['smoothing_length']
    radius2 = cx.binary('mul', radius)
    radius5 = cx.binary('mul', radius2)
    cx.issue('mul', radius5, radius5, radius)
    coefficient = cx.binary('fill', radius, 945 / (32 * pi))
    scale = emit_div(cx, coefficient, radius5, seed=_exact, steps=0)
    inverse = emit_recip(cx, radius2, seed=_exact, steps=0)
    _release(cx, coefficient, radius5)
    ones = cx.binary('fill', squared, 1.)
    limit = cx.binary('mul_rows', ones, radius2)
    inside = cx.binary('greater', limit, squared)
    cx.issue('mul', inside, inside, enabled_pair)
    _release(cx, enabled_pair, limit, radius2)
    cx.issue('mul_rows', squared, squared, inverse)
    cx.issue('sub', squared, ones, squared)
    cx.issue('mul_rows', ones, ones, scale)
    cx.issue('mul', ones, ones, squared)
    cx.issue('mul', ones, ones, squared)
    grad = _scale(cx, ones, delta)
    _release(cx, ones, squared, inverse, scale, delta)
    weights = []
    for endpoint in (right, left):
        weighted = _scale(cx, endpoint[3], grad)
        weights.append(_masked_vector(cx, inside, weighted))
        _release(cx, weighted, endpoint[3])
    velocity_difference = _masked_vector(cx, inside, relative)
    _release(cx, grad, relative, inside)
    return weights, velocity_difference


def _inverse_norm(cx, vector):
    squared = emit_dot3(cx, vector, vector)
    zero = cx.binary('fill', squared, 0.)
    positive = cx.binary('greater', squared, zero)
    safe = cx.select(positive, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    _release(cx, zero, safe)
    return squared, inverse, positive


def emit(cx, model, constants):
    """Both endpoint differences reverse together, so both sums use positive weights."""
    fields = cx.fields
    velocity = fields['vel']
    ordinal = cx.temp(velocity.shape[0], 1, nl.int32)
    for particle in range(ordinal.shape[0]):
        row = ordinal.rows(particle, 1)
        cx.issue('fill', row, row, particle)
    weights, relative = _weights(cx, ordinal)
    curl = _scatter(cx, ordinal, [emit_cross(cx, weight, relative) for weight in weights])
    cx.release(relative)
    strength, inverse, positive = _inverse_norm(cx, curl)
    cx.issue('mul', strength, strength, inverse)
    _release(cx, inverse, positive)
    first, second = (_gather(cx, ordinal, end, strength)[0] for end in range(2))
    difference = cx.binary('sub', second, first)
    _release(cx, first, second, strength)
    gradient = _scatter(cx, ordinal, [_scale(cx, difference, weight) for weight in weights])
    _release(cx, difference, ordinal, *weights)
    squared, inverse, positive = _inverse_norm(cx, gradient)
    normal = _scale(cx, inverse, gradient)
    _release(cx, squared, inverse)
    force = emit_cross(cx, normal, curl)
    cx.release(normal)
    moving = cx.binary('lt', fields['fixed'], 1.)
    cx.issue('mul', moving, moving, positive)
    cx.release(positive)
    amount = cx.binary('mul_rows', moving, fields['epsilon'])
    step = cx.binary('mul_rows', moving, fields['dt'])
    cx.release(moving)
    scaled = _scale(cx, amount, force)
    zero = cx.binary('fill', amount, 0.)
    cx.issue('greater', amount, amount, zero)
    acceleration = _masked_vector(cx, amount, scaled)
    _release(cx, zero, scaled)
    correction = _scale(cx, step, acceleration)
    _release(cx, amount, step, force)
    changed = cx.binary('abs', correction)
    zero = cx.binary('fill', correction, 0.)
    cx.issue('greater', changed, changed, zero)
    updated = cx.binary('add', velocity, correction)
    cx.issue('copy_if', velocity, updated, changed)
    _release(cx, changed, zero, updated)
    fields.update(curl=curl, gradient=gradient, acceleration=acceleration, correction=correction)


def build(nparticle, nslot, G=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and pair capacities')
    cx = _conv.Context(G)
    specs = [(nparticle, 3)] * 2 + [(nparticle, 1)] * 2 + [(1, 1)] * 3
    specs += [(nparticle, 1)] * 2 + [(nslot, 2), (nslot, 1)]
    for index, (name, shape) in enumerate(zip(BINDING.reads, specs, strict=True)):
        cx.fields[name] = cx.temp(*shape, nl.float32 if index < 7 else nl.int32)
    emit(cx, None, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(specs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(pos, vel, mass, density, smoothing_length, epsilon, dt, valid, fixed, pair, pair_valid):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, vel, mass, density, smoothing_length, epsilon, dt,
                                      valid, fixed, pair, pair_valid)):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(specs)], (np.float32,) * 7 + (np.int32,) * 4)


def sph_vorticity(pos, vel, mass, density, smoothing_length, epsilon, dt, valid, fixed, pair, pair_valid, *, G=1):
    """Validate vorticity arrays and launch one fused simulation per physical batch."""
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[2] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    data = SimpleNamespace(nenv=nenv, pos=pos, vel=np.asarray(vel, np.float32), mass=np.asarray(mass, np.float32),
                           density=np.asarray(density, np.float32), valid=np.asarray(valid, bool),
                           fixed=np.asarray(fixed, bool), pair=np.asarray(pair),
                           pair_valid=np.asarray(pair_valid, bool))
    if data.vel.shape != pos.shape or any(field.shape != pos.shape[:2] for field in
                                         (data.mass, data.density, data.valid, data.fixed)):
        raise ValueError('particle fields must match pos')
    for name, value in (('smoothing_length', smoothing_length), ('epsilon', epsilon), ('dt', dt)):
        scalar = np.asarray(value, np.float32)
        if (name != 'dt' and scalar.ndim) or any(not isfinite(item) or item < 0 for item in scalar.flat):
            raise ValueError(name)
        if name == 'smoothing_length' and scalar == 0:
            raise ValueError(name)
        setattr(data, name, np.broadcast_to(scalar, (nenv,)))
    enabled = data.pair_valid
    if (enabled.ndim != 2 or len(enabled) != nenv or data.pair.shape != (*enabled.shape, 2)
            or data.pair.dtype.kind not in 'iu'):
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    for first, second in data.pair[enabled]:
        if not (0 <= first < count and 0 <= second < count and first != second):
            raise ValueError('enabled pairs require distinct local particle IDs')
    if not enabled.shape[1]:
        data.pair = np.zeros((nenv, 1, 2), np.int32)
        data.pair_valid = np.zeros((nenv, 1), bool)
    result = {name: np.empty_like(pos) for name in BINDING.writes}
    if not count:
        return result
    kernel = build(count, data.pair.shape[1], G)
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        start = batch * width
        size = min(width, nenv - start)
        for name, output in zip(BINDING.writes, kernel.simulate_batch(*args), strict=True):
            result[name][start:start + size] = output.reshape(width, count, 3)[:size]
    return result
