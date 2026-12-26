"""Synchronous SPH heat exchange on runtime neighbor slots."""

from math import isfinite, pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.sph.core import sph_force_accumulate
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sph_heat_transport', ('pos', 'mass', 'density', 'temperature', 'conductivity', 'heat_capacity',
                                        'smoothing_length', 'dt', 'valid', 'pair', 'pair_valid', 'fixed',
                                        'boundary_heat_rate'),
                  ('pair_heat_rate', 'heat_rate', 'temperature', 'fixed_heat'))


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _divide(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=_exact, steps=0)


def _particles(cx, fields):
    mass = fields['mass']
    zero = cx.binary('fill', mass, 0.)
    active = cx.binary('copy', fields['valid'])
    for name in ('pos', 'mass', 'density', 'temperature', 'conductivity', 'heat_capacity', 'boundary_heat_rate'):
        field = fields[name]
        magnitude = cx.binary('mask_bits', field, 0x7fffffff)
        finite = cx.binary('lt', magnitude, float('inf'))
        cx.release(magnitude)
        for axis in range(field.shape[1]):
            cx.issue('mul', active, active, finite.cols(axis))
        cx.release(finite)
        if name in ('mass', 'density', 'heat_capacity', 'conductivity'):
            good = cx.binary('ge', field, 0.) if name == 'conductivity' else cx.binary('greater', field, zero)
            cx.issue('mul', active, active, good)
            cx.release(good)
    conducting = cx.binary('greater', fields['conductivity'], zero)
    cx.issue('mul', conducting, conducting, active)
    cx.release(zero)
    numerator = cx.select(conducting, mass, 0.)
    denominator = cx.select(conducting, fields['density'], 1.)
    volume = _divide(cx, numerator, denominator)
    _release(cx, numerator, denominator)
    packed = cx.temp(mass.shape[0], 6)
    cx.issue('fill', packed, packed, 0.)
    for axis in range(3):
        cx.issue('copy_if', packed.cols(axis), fields['pos'].cols(axis), conducting)
    cx.issue('copy_if', packed.cols(3), fields['temperature'], conducting)
    cx.issue('copy_if', packed.cols(4), fields['conductivity'], conducting)
    cx.issue('copy', packed.cols(5), volume)
    _release(cx, volume, conducting)
    return active, packed


def _route(cx, dest, source, indices, target, mask):
    cx.ops.append(('sph_match', mask.ref(), indices.ref(), target.ref()))
    cx.ops.append(('sph_select', dest.ref(), source.ref(), mask.ref()))
    cx.instructions['Vector'] += 2


def _distance(cx, delta):
    squared = emit_dot3(cx, delta, delta)
    safe = cx.select(squared, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    distance = cx.binary('mul', squared, inverse)
    residual = cx.binary('mul', distance)
    cx.issue('sub', residual, squared, residual)
    cx.issue('mul', residual, residual, inverse)
    cx.issue('scale', residual, residual, .5)
    cx.issue('add', distance, distance, residual)
    _release(cx, safe, inverse, residual, squared)
    return distance


def _flux(cx, left, right, radius, enabled):
    delta = cx.binary('sub', left.cols(0, 3), right.cols(0, 3))
    distance = _distance(cx, delta)
    cx.release(delta)
    ones = cx.binary('fill', distance, 1.)
    support = cx.binary('mul_rows', ones, radius)
    cx.release(ones)
    keep = cx.binary('greater', support, distance)
    cx.issue('mul', keep, keep, enabled)
    cx.issue('sub', support, support, distance)
    cx.release(distance)
    zero = cx.binary('fill', support, 0.)
    for end in (left, right):
        positive = cx.binary('greater', end.cols(4), zero)
        cx.issue('mul', keep, keep, positive)
        cx.release(positive)
    cx.release(zero)
    total = cx.binary('add', left.cols(4), right.cols(4))
    safe = cx.select(keep, total, 1.)
    cx.release(total)
    product = cx.binary('scale', left.cols(4), 2.)
    cx.issue('mul', product, product, right.cols(4))
    mean = _divide(cx, product, safe)
    _release(cx, product, safe)
    square = cx.binary('mul', radius)
    fourth = cx.binary('mul', square)
    sixth = cx.binary('mul', fourth, square)
    _release(cx, fourth, square)
    coefficient = cx.binary('fill', radius, 45 / pi)
    scale = _divide(cx, coefficient, sixth)
    _release(cx, coefficient, sixth)
    cx.issue('mul_rows', support, support, scale)
    cx.release(scale)
    volumes = cx.binary('mul', left.cols(5), right.cols(5))
    difference = cx.binary('sub', right.cols(3), left.cols(3))
    for factor in (volumes, support, difference):
        cx.issue('mul', mean, mean, factor)
        cx.release(factor)
    rates = cx.temp(left.shape[0], 2)
    cx.issue('fill', rates, rates, 0.)
    cx.issue('copy_if', rates.cols(0), mean, keep)
    cx.issue('neg', mean, mean)
    cx.issue('copy_if', rates.cols(1), mean, keep)
    _release(cx, mean, keep)
    return rates


def emit(cx, fields):
    active, packed = _particles(cx, fields)
    pair = fields['pair']
    count, slots = packed.shape[0], pair.shape[0]
    ordinal = cx.temp(count, 1, nl.int32)
    mask = cx.temp(slots, 1, nl.int32)
    ends = [cx.temp(slots, 6) for _ in range(2)]
    for end in ends:
        cx.issue('fill', end, end, 0.)
    for particle in range(count):
        index = ordinal.rows(particle, 1)
        cx.issue('fill', index, index, particle)
        for side, end in enumerate(ends):
            _route(cx, end, packed.rows(particle, 1), pair.cols(side), index, mask)
    _release(cx, mask, packed)
    rates = _flux(cx, *ends, fields['smoothing_length'], fields['pair_valid'])
    _release(cx, *ends)
    net = cx.binary('fill', active, 0.)
    owner = cx.temp(count, 1, nl.int32)
    term = cx.temp(count, 1)
    for slot in range(slots):
        for side in range(2):
            cx.issue('fill', term, term, 0.)
            _route(cx, term, rates.rows(slot, 1).cols(side), ordinal, pair.rows(slot, 1).cols(side), owner)
            cx.issue('add', net, net, term)
    _release(cx, owner, ordinal, term)
    boundary = cx.select(active, fields['boundary_heat_rate'], 0.)
    cx.issue('add', net, net, boundary)
    cx.release(boundary)
    energy = cx.binary('mul_rows', net, fields['dt'])
    reservoir = cx.select(fields['fixed'], energy, 0.)
    capacity = cx.select(active, fields['heat_capacity'], 1.)
    increment = _divide(cx, energy, capacity)
    cx.release(capacity)
    old = fields['temperature']
    moving = cx.binary('mask_bits', energy, 0x7fffffff)
    updated = cx.binary('add', old, increment)
    temperature = cx.select(moving, updated, old)
    cx.issue('copy_if', temperature, old, fields['fixed'])
    _release(cx, moving, updated, increment, energy, active)
    return rates, net, temperature, reservoir


def build(nparticle, nslot, G=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and slot capacities')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = 1 if name in ('dt', 'smoothing_length') else nslot if name in ('pair', 'pair_valid') else nparticle
        width = {'pos': 3, 'pair': 2}.get(name, 1)
        dtype = nl.int32 if name in ('valid', 'pair', 'pair_valid', 'fixed') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    outputs = tuple(tile.slot for tile in emit(cx, cx.fields))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(pos, mass, density, temperature, conductivity, heat_capacity, smoothing_length, dt, valid, pair,
               pair_valid, fixed, boundary_heat_rate):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, mass, density, temperature, conductivity, heat_capacity, smoothing_length,
                                      dt, valid, pair, pair_valid, fixed, boundary_heat_rate)):
            nisa.dma_copy(dst=slots[idx], src=source)
        sph_force_accumulate.execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:inputs])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:inputs], types)


def sph_heat_transport(pos, mass, density, temperature, conductivity, heat_capacity, smoothing_length,
                       dt, valid, pair, pair_valid, fixed, boundary_heat_rate, *, G=1):
    """Validate and batch the array interface for NKI simulation."""
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    radius = np.asarray(smoothing_length, np.float32)
    step = np.asarray(dt, np.float32)
    if radius.ndim or not isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if step.shape not in ((), (nenv,)) or not all(isfinite(value) and value >= 0 for value in step.flat):
        raise ValueError('expected nonnegative finite dt scalar or (env,)')
    pair = np.asarray(pair)
    enabled = np.asarray(pair_valid, bool)
    if enabled.ndim != 2 or len(enabled) != nenv or pair.shape != (*enabled.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    for first, second in pair[enabled]:
        if not (0 <= first < count and 0 <= second < count and first != second):
            raise ValueError('enabled pairs require distinct local particle IDs')
    slots = enabled.shape[1]
    data = SimpleNamespace(nenv=nenv, pos=pos, smoothing_length=np.broadcast_to(radius, (nenv,)),
                           dt=np.broadcast_to(step, (nenv,)), pair=pair, pair_valid=enabled)
    for name, field in (('mass', mass), ('density', density), ('temperature', temperature),
                        ('conductivity', conductivity), ('heat_capacity', heat_capacity), ('valid', valid),
                        ('fixed', fixed), ('boundary_heat_rate', boundary_heat_rate)):
        array = np.asarray(field, bool if name in ('valid', 'fixed') else np.float32)
        if array.shape != (nenv, count):
            raise ValueError('particle fields must match pos (env, particle)')
        setattr(data, name, array)
    outputs = {name: np.empty(pair.shape if name == 'pair_heat_rate' else (nenv, count), np.float32)
               for name in BINDING.writes}
    if not count or not nenv:
        outputs['pair_heat_rate'].fill(0.)
        return outputs
    if not slots:
        data.pair = np.zeros((nenv, 1, 2), np.int32)
        data.pair_valid = np.zeros((nenv, 1), bool)
    kernel = build(count, max(slots, 1), G)
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        for target, result in zip(outputs.values(), kernel.simulate_batch(*args), strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            chunk[:] = result.reshape(width, -1, *target.shape[2:])[:len(chunk), :target.shape[1]]
    return outputs


run = sph_heat_transport
