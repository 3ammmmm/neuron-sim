"""Fixed-sweep implicit SPH heat exchange with resident signed edge heat."""

from math import isfinite, pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _join, _release, emit_dot3
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.sph.core.sph_force_accumulate import execute_ops
from neuron_sim.sph.transport.sph_tensor_conduction.kernel import _gather, _inverse, _require, _route
from neuron_sim.types import Binding

BINDING = Binding('sph_implicit_heat',
                  ('pos', 'mass', 'density', 'temperature', 'conductivity', 'heat_capacity',
                   'smoothing_length', 'dt', 'valid', 'pair', 'pair_valid', 'fixed', 'boundary_heat_rate'),
                  ('pair_conductance', 'pair_heat', 'temperature', 'enthalpy', 'fixed_heat', 'residual'))


def _particles(cx):
    fields = cx.fields
    active = cx.binary('copy', fields['valid'])
    zero = cx.binary('fill', active, 0.)
    for name in (*BINDING.reads[:6], 'boundary_heat_rate'):
        absolute = cx.binary('mask_bits', fields[name], 0x7fffffff)
        _require(cx, active, cx.binary('lt', absolute, float('inf')))
        cx.release(absolute)
    for name in ('mass', 'density', 'heat_capacity'):
        _require(cx, active, cx.binary('greater', fields[name], zero))
    _require(cx, active, cx.binary('ge', fields['conductivity'], 0.))
    free = cx.binary('lt', fields['fixed'], 1.)
    cx.issue('mul', free, free, active)
    capacity = cx.select(active, fields['heat_capacity'], 1.)
    inverse = _inverse(cx, capacity)
    cx.issue('mul', inverse, inverse, free)
    source = cx.select(active, fields['boundary_heat_rate'], 0.)
    cx.issue('mul_rows', source, source, fields['dt'])
    density = cx.select(active, fields['density'], 1.)
    volume = _inverse(cx, density)
    cx.issue('mul', volume, volume, fields['mass'])
    conductivity = cx.select(active, fields['conductivity'], 0.)
    record = _join(cx, fields['pos'], volume, conductivity, fields['fixed'])
    _release(cx, zero, density, volume, conductivity)
    return active, free, capacity, inverse, source, record


def _network(cx, record, ordinal):
    pair = cx.fields['pair']
    left, right = (_gather(cx, record, pair.cols(end), ordinal) for end in range(2))
    cx.release(record)
    delta = cx.binary('sub', left.cols(0, 3), right.cols(0, 3))
    squared = emit_dot3(cx, delta, delta)
    zero = cx.binary('fill', squared, 0.)
    positive = cx.binary('greater', squared, zero)
    safe = cx.select(positive, squared, 1.)
    distance = emit_rsqrt(cx, safe, seed=lambda context, tile: context.binary('rsqrt_exact', tile), steps=0)
    cx.issue('mul', distance, distance, squared)
    _release(cx, delta, squared, positive, safe)
    radius = cx.fields['smoothing_length']
    gap = cx.binary('fill', distance, 1.)
    cx.issue('mul_rows', gap, gap, radius)
    inside = cx.binary('greater', gap, distance)
    cx.issue('mul', inside, inside, cx.fields['pair_valid'])
    for endpoint in (left, right):
        _require(cx, inside, cx.binary('greater', endpoint.cols(4), zero))
    cx.issue('sub', gap, gap, distance)
    power = cx.binary('mul', radius)
    cx.issue('mul', power, power, radius)
    cx.issue('mul', power, power)
    factor = _inverse(cx, power)
    cx.issue('scale', factor, factor, 45 / pi)
    cx.issue('mul_rows', gap, gap, factor)
    _release(cx, zero, distance, power, factor)
    total = cx.binary('add', left.cols(4), right.cols(4))
    safe = cx.select(inside, total, 1.)
    mean = _inverse(cx, safe)
    product = cx.binary('mul', left.cols(4), right.cols(4))
    cx.issue('scale', product, product, 2.)
    for term in (product, left.cols(3), right.cols(3), gap):
        cx.issue('mul', mean, mean, term)
    conductance = cx.select(inside, mean, 0.)
    reservoirs = cx.binary('mul', left.cols(5), right.cols(5))
    _release(cx, left, right, total, safe, mean, product, gap)
    return conductance, reservoirs, inside


def _accumulate(cx, ordinal, values, inside=None, initial=None):
    pair = cx.fields['pair']
    result = cx.binary('fill', ordinal, 0.) if initial is None else cx.binary('copy', initial)
    owner = cx.temp(*ordinal.shape, nl.int32)
    term = cx.temp(*ordinal.shape)
    for end in range(2):
        operation = 'sub' if end and initial is not None else 'add'
        for slot in range(pair.shape[0]):
            cx.issue('fill', term, term, 0.)
            _route(cx, owner, ordinal, pair.rows(slot, 1).cols(end), term, values.rows(slot, 1))
            if inside is None:
                cx.issue(operation, result, result, term)
            else:
                cx.issue('mul_rows', owner, owner, inside.rows(slot, 1))
                cx.issue(operation, term, result, term)
                cx.issue('copy_if', result, term, owner)
    _release(cx, owner, term)
    return result


def _relaxation(cx, ordinal, weight, inverse, reservoirs):
    degree = _accumulate(cx, ordinal, weight)
    cx.issue('mul', degree, degree, inverse)
    peak = cx.binary('copy', degree.rows(0, 1))
    for particle in range(1, degree.shape[0]):
        row = degree.rows(particle, 1)
        larger = cx.binary('greater', row, peak)
        cx.issue('copy_if', peak, row, larger)
        cx.release(larger)
    cx.issue('scale', peak, peak, 2.)
    cx.issue('offset', peak, peak, 1.)
    alpha = _inverse(cx, peak)
    ones = cx.binary('fill', weight, 1.)
    relax = cx.binary('mul_rows', ones, alpha)
    cx.issue('copy_if', relax, ones, reservoirs)
    _release(cx, degree, peak, alpha, ones)
    return relax


def emit(cx, iterations, constants=()):
    fields = cx.fields
    active, free, capacity, inverse, source, record = _particles(cx)
    ordinal = cx.temp(*free.shape, nl.int32)
    for particle in range(free.shape[0]):
        row = ordinal.rows(particle, 1)
        cx.issue('fill', row, row, particle)
    conductance, reservoirs, inside = _network(cx, record, ordinal)
    weight = cx.binary('mul_rows', conductance, fields['dt'])
    relax = _relaxation(cx, ordinal, weight, inverse, reservoirs)
    cx.release(reservoirs)
    exchange = cx.binary('fill', weight, 0.)
    initial = fields['temperature']
    zero = cx.binary('fill', initial, 0.)
    for sweep in range(iterations + 1):
        heat = _accumulate(cx, ordinal, exchange, inside, source)
        change = cx.binary('mul', heat, inverse)
        magnitude = cx.binary('abs', heat)
        moving = cx.binary('greater', magnitude, zero)
        cx.issue('mul', moving, moving, free)
        cx.issue('add', change, initial, change)
        updated = cx.select(moving, change, initial)
        _release(cx, change, magnitude, moving)
        first, second = (_gather(cx, updated, fields['pair'].cols(end), ordinal) for end in range(2))
        difference = cx.binary('sub', second, first)
        cx.issue('mul', difference, difference, weight)
        target = cx.select(inside, difference, 0.)
        _release(cx, first, second, difference)
        if sweep < iterations:
            cx.issue('sub', target, target, exchange)
            cx.issue('mul', target, target, relax)
            cx.issue('add', exchange, exchange, target)
            _release(cx, target, updated, heat)
    _release(cx, zero, inverse, weight, relax)
    pair_heat = cx.temp(exchange.shape[0], 2)
    cx.issue('fill', pair_heat, pair_heat, 0.)
    cx.issue('copy', pair_heat.cols(0), exchange)
    cx.issue('neg', exchange, exchange)
    cx.issue('copy_if', pair_heat.cols(1), exchange, inside)
    demand = _accumulate(cx, ordinal, target, inside, source)
    _release(cx, exchange, inside, ordinal, target, source)
    delta = cx.binary('sub', updated, initial)
    cx.issue('mul', delta, delta, capacity)
    cx.issue('sub', demand, demand, delta)
    residual = cx.select(free, demand, 0.)
    base = cx.binary('mul', capacity, initial)
    enthalpy = cx.select(active, base, 0.)
    cx.issue('add', base, base, heat)
    cx.issue('copy_if', enthalpy, base, free)
    fixed_heat = cx.select(fields['fixed'], heat, 0.)
    _release(cx, delta, demand, active, free, base, capacity, heat)
    return conductance, pair_heat, updated, enthalpy, fixed_heat, residual


def build(nparticle, nslot, iterations, G=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and slot capacities')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = nslot if name.startswith('pair') else 1 if name in ('dt', 'smoothing_length') else nparticle
        width = {'pos': 3, 'pair': 2}.get(name, 1)
        dtype = nl.int32 if name in ('valid', 'pair', 'pair_valid', 'fixed') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    outputs = tuple(tile.slot for tile in emit(cx, int(iterations)))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(pos, mass, density, temperature, conductivity, heat_capacity, smoothing_length, dt,
               valid, pair, pair_valid, fixed, boundary_heat_rate):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, mass, density, temperature, conductivity, heat_capacity, smoothing_length,
                                      dt, valid, pair, pair_valid, fixed, boundary_heat_rate)):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 8 + (np.int32,) * 4 + (np.float32,))


def _pack(pos, mass, density, temperature, conductivity, heat_capacity, smoothing_length, dt, valid,
          pair, pair_valid, fixed, boundary_heat_rate):
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    data = SimpleNamespace(nenv=nenv, pos=pos if count else np.zeros((nenv, 1, 3), np.float32))
    for name, value in zip((*BINDING.reads[1:6], 'valid', 'fixed', 'boundary_heat_rate'),
                           (mass, density, temperature, conductivity, heat_capacity, valid, fixed, boundary_heat_rate),
                           strict=True):
        field = np.asarray(value, bool if name in ('valid', 'fixed') else np.float32)
        if field.shape != (nenv, count):
            raise ValueError(f'{name} must match pos')
        setattr(data, name, field if count else np.zeros((nenv, 1), field.dtype))
    radius, step = np.asarray(smoothing_length, np.float32), np.asarray(dt, np.float32)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if step.shape not in ((), (nenv,)) or not all(isfinite(value) and value >= 0 for value in step.flat):
        raise ValueError('expected finite nonnegative dt scalar or (env,)')
    data.smoothing_length = np.broadcast_to(radius, (nenv,))
    data.dt = np.broadcast_to(step, (nenv,))
    pair, enabled = np.asarray(pair), np.asarray(pair_valid, bool)
    if enabled.ndim != 2 or len(enabled) != nenv or pair.shape != (*enabled.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    for first, second in pair[enabled]:
        if not (0 <= first < count and 0 <= second < count and first != second):
            raise ValueError('enabled pairs require distinct local particle IDs')
    slots = enabled.shape[1]
    data.pair = pair if slots else np.zeros((nenv, 1, 2), np.int32)
    data.pair_valid = enabled if slots else np.zeros((nenv, 1), bool)
    return data, count, slots


def sph_implicit_heat(pos, mass, density, temperature, conductivity, heat_capacity, smoothing_length, dt,
                      valid, pair, pair_valid, fixed, boundary_heat_rate, iterations, *, G=1):
    data, count, slots = _pack(pos, mass, density, temperature, conductivity, heat_capacity, smoothing_length,
                               dt, valid, pair, pair_valid, fixed, boundary_heat_rate)
    kernel = build(max(1, count), max(1, slots), iterations, G)
    tails = ((slots,), (slots, 2), (count,), (count,), (count,), (count,))
    result = {name: np.empty((data.nenv, *tail), np.float32) for name, tail in zip(kernel.writes, tails, strict=True)}
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        start = batch * width
        size = min(width, data.nenv - start)
        for field, output in zip(result.values(), kernel.simulate_batch(*args), strict=True):
            field[start:start + size] = output.reshape(width, -1, *field.shape[2:])[:size, :field.shape[1]]
    return result
