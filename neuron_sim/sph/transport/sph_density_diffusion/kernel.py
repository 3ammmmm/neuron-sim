"""One synchronous SPH density diffusion step on runtime neighbor slots."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _join, _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.sph.core.sph_force_accumulate import execute_ops
from neuron_sim.types import Binding

BINDING = Binding('sph_density_diffusion',
                  ('pos', 'mass', 'density', 'smoothing_length', 'diffusivity', 'dt', 'valid', 'pair', 'pair_valid'),
                  ('pair_exchange', 'exchange', 'density_rate', 'density'))


def _particles(cx):
    fields = cx.fields
    mass, density = fields['mass'], fields['density']
    state = _join(cx, fields['pos'], mass, density)
    exponent = cx.binary('mask_bits', state, 0x7f800000)
    cx.issue('le', exponent, exponent, 2.**127)
    active = cx.temp(*mass.shape)
    cx.issue('min_cols', active, exponent)
    cx.release(exponent)
    zero = cx.binary('fill', mass, 0.)
    for value in (mass, density):
        positive = cx.binary('greater', value, zero)
        cx.issue('mul', active, active, positive)
        cx.release(positive)
    cx.release(zero)
    enabled = cx.select(fields['valid'], active, 0.)
    cx.release(active)
    numerator = cx.select(enabled, mass, 1.)
    denominator = cx.select(enabled, density, 1.)
    volume = emit_div(cx, numerator, denominator)
    _release(cx, numerator, denominator)
    cx.issue('copy', state.cols(3), volume)
    return state, enabled, volume


def _route(cx, operation, dest, source, index):
    cx.ops.append((operation, dest.ref(), source.ref(), index.ref()))
    cx.instructions['Vector'] += 1


def _gather(cx, state, enabled, ordinal, end):
    ids = cx.fields['pair'].cols(end)
    result = cx.temp(ids.shape[0], state.shape[1])
    cx.issue('fill', result, result, 0.)
    match = cx.temp(*ids.shape, nl.int32)
    for particle in range(state.shape[0]):
        _route(cx, 'sph_match', match, ids, ordinal.rows(particle, 1))
        mask = cx.binary('mul_rows', match, enabled.rows(particle, 1))
        _route(cx, 'sph_select', result, state.rows(particle, 1), mask)
        cx.release(mask)
    cx.release(match)
    return result


def _flux(cx, left, right):
    fields = cx.fields
    radius = fields['smoothing_length']
    delta = cx.binary('sub', left.cols(0, 3), right.cols(0, 3))
    squared = emit_dot3(cx, delta, delta)
    cx.release(delta)
    zero = cx.binary('fill', squared, 0.)
    positive = cx.binary('greater', squared, zero)
    safe = cx.select(positive, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    _release(cx, positive, safe)
    distance = cx.binary('mul', squared, inverse)
    _release(cx, squared, inverse)
    gap = cx.binary('fill', distance, 1.)
    cx.issue('mul_rows', gap, gap, radius)
    cx.issue('sub', gap, gap, distance)
    cx.release(distance)
    inside = cx.binary('greater', gap, zero)
    for endpoint in (left, right):
        present = cx.binary('greater', endpoint.cols(3), zero)
        cx.issue('mul', inside, inside, present)
        cx.release(present)
    enabled = cx.select(fields['pair_valid'], inside, 0.)
    _release(cx, inside, zero)
    power = cx.binary('mul', radius)
    cx.issue('mul', power, power, radius)
    cx.issue('mul', power, power)
    factor = cx.binary('fill', radius, 45 / pi)
    scale = emit_div(cx, factor, power)
    _release(cx, factor, power)
    cx.issue('mul_rows', gap, gap, scale)
    cx.release(scale)
    flux = cx.binary('mul', left.cols(3), right.cols(3))
    cx.issue('mul_rows', flux, flux, fields['diffusivity'])
    cx.issue('mul', flux, flux, gap)
    cx.release(gap)
    jump = cx.binary('sub', right.cols(4), left.cols(4))
    cx.issue('mul', flux, flux, jump)
    pairs = fields['pair_exchange']
    cx.issue('fill', pairs, pairs, 0.)
    cx.issue('copy_if', pairs.cols(0), flux, enabled)
    cx.issue('neg', flux, flux)
    cx.issue('copy_if', pairs.cols(1), flux, enabled)
    _release(cx, jump, flux, enabled)


def emit(cx, model, constants):
    fields = cx.fields
    state, enabled, volume = _particles(cx)
    exchange = fields['exchange']
    ordinal = cx.temp(*exchange.shape, nl.int32)
    for particle in range(exchange.shape[0]):
        row = ordinal.rows(particle, 1)
        cx.issue('fill', row, row, particle)
    ends = [_gather(cx, state, enabled, ordinal, end) for end in range(2)]
    _release(cx, state, enabled)
    _flux(cx, *ends)
    _release(cx, *ends)
    owner = cx.temp(*exchange.shape, nl.int32)
    term = cx.temp(*exchange.shape)
    cx.issue('fill', exchange, exchange, 0.)
    for slot in range(fields['pair'].shape[0]):
        for end in range(2):
            _route(cx, 'sph_match', owner, ordinal, fields['pair'].rows(slot, 1).cols(end))
            cx.issue('fill', term, term, 0.)
            _route(cx, 'sph_select', term, fields['pair_exchange'].rows(slot, 1).cols(end), owner)
            cx.issue('add', exchange, exchange, term)
    _release(cx, ordinal, owner, term)
    rate = emit_div(cx, exchange, volume)
    cx.release(volume)
    cx.issue('copy', fields['density_rate'], rate)
    cx.issue('mul_rows', rate, rate, fields['dt'])
    density = fields['density']
    updated = cx.binary('add', density, rate)
    magnitude = cx.binary('abs', rate)
    cx.issue('fill', rate, rate, 0.)
    cx.issue('greater', magnitude, magnitude, rate)
    cx.issue('copy_if', density, updated, magnitude)
    _release(cx, rate, updated, magnitude)


def build(nparticle, nslot, G=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive physical capacities')
    cx = _conv.Context(G)
    cx.fields.update(pos=cx.temp(nparticle, 3), mass=cx.temp(nparticle, 1), density=cx.temp(nparticle, 1),
                     smoothing_length=cx.temp(1, 1), diffusivity=cx.temp(1, 1), dt=cx.temp(1, 1),
                     valid=cx.temp(nparticle, 1, nl.int32), pair=cx.temp(nslot, 2, nl.int32),
                     pair_valid=cx.temp(nslot, 1, nl.int32), pair_exchange=cx.temp(nslot, 2),
                     exchange=cx.temp(nparticle, 1), density_rate=cx.temp(nparticle, 1))
    emit(cx, None, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(pos, mass, density, smoothing_length, diffusivity, dt, valid, pair, pair_valid):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, mass, density, smoothing_length, diffusivity, dt, valid, pair, pair_valid)):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 6 + (np.int32,) * 3)


def _pack(pos, mass, density, smoothing_length, diffusivity, dt, valid, pair, pair_valid):
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    mass, density = np.asarray(mass, np.float32), np.asarray(density, np.float32)
    valid, flags = np.asarray(valid, bool), np.asarray(pair_valid, bool)
    pair = np.asarray(pair)
    if not mass.shape == density.shape == valid.shape == (nenv, count):
        raise ValueError('particle fields must match pos')
    if flags.ndim != 2 or len(flags) != nenv or pair.shape != (*flags.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    ends = pair[flags]
    if np.any(ends < 0) or np.any(ends >= count) or np.any(ends[:, 0] == ends[:, 1]):
        raise ValueError('enabled pairs require distinct local particle IDs')
    radius, coefficient = np.asarray(smoothing_length, np.float32), np.asarray(diffusivity, np.float32)
    step = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if (coefficient.ndim or not np.isfinite(coefficient) or coefficient < 0
            or not np.all(np.isfinite(step) & (step >= 0))):
        raise ValueError('expected finite nonnegative diffusivity and dt')
    if not flags.shape[1]:
        flags = np.zeros((nenv, 1), bool)
        pair = np.zeros((nenv, 1, 2), np.int32)
    if not count:
        pos = np.zeros((nenv, 1, 3), np.float32)
        mass = density = valid = np.zeros((nenv, 1), np.float32)
    return SimpleNamespace(nenv=nenv, pos=pos, mass=mass, density=density, valid=valid, pair=pair, pair_valid=flags,
                           smoothing_length=np.broadcast_to(radius, (nenv,)),
                           diffusivity=np.broadcast_to(coefficient, (nenv,)), dt=step)


def sph_density_diffusion(pos, mass, density, smoothing_length, diffusivity, dt, valid, pair, pair_valid, *, G=1):
    data = _pack(pos, mass, density, smoothing_length, diffusivity, dt, valid, pair, pair_valid)
    leaf = build(data.pos.shape[1], data.pair.shape[1], G)
    width = 128 * G
    result = {name: np.empty(np.shape(pair) if name == 'pair_exchange' else np.shape(density), np.float32)
              for name in BINDING.writes}
    for batch, args in enumerate(leaf.batches(data)):
        for target, output in zip(result.values(), leaf.simulate_batch(*args), strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            chunk[:] = output.reshape(width, -1, *target.shape[2:])[:len(chunk), :target.shape[1]]
    return result
