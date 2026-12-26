"""Runtime SPH interface reconstruction, capillary stress and limited mass transfer."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _join, _scale, emit_dot3
from neuron_sim.sph.core.sph_force_accumulate import execute_ops
from neuron_sim.sph.transport.sph_tensor_conduction.kernel import _gather, _inverse, _require, _route
from neuron_sim.types import Binding

_PARTICLES = ('pos', 'vel', 'mass', 'density', 'material', 'temperature', 'concentration', 'valid')
_PARAMS = ('smoothing_length', 'diffusivity', 'tension', 'temperature_slope', 'concentration_slope',
           'dt', 'gradient_threshold')
_VECTORS = ('gradient', 'normal', 'concentration_tangent', 'temperature_tangent', 'traction', 'force', 'vel')
BINDING = Binding('sph_solutal_capillary', (*_PARTICLES, *_PARAMS, 'pair', 'pair_valid'),
                  (*_VECTORS, 'interface', 'curvature', 'tension', 'pair_force', 'concentration',
                   'exchange', 'pair_exchange'))


def _sqrt(cx, squared):
    positive = cx.binary('greater', squared, cx.binary('fill', squared, 0.))
    safe = cx.select(positive, squared, 1.)
    result = cx.temp(*squared.shape)
    cx.ops.append(('sqrt', result.ref(), safe.ref(), None))
    cx.instructions['GpSimd'] += 1
    return cx.select(positive, result, 0.)


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op == 'sqrt':
            nisa.activation(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                            op=nl.sqrt, engine=nisa.engine.gpsimd)
        else:
            execute_ops(slots, ((op, dest, left, right),))


def _scatter(cx, ordinal, records):
    pair = cx.fields['pair']
    owner = cx.temp(*ordinal.shape, nl.int32)
    term = cx.temp(ordinal.shape[0], records[0].shape[1])
    total = cx.binary('fill', term, 0.)
    for slot in range(pair.shape[0]):
        for end, record in enumerate(records):
            cx.issue('fill', term, term, 0.)
            _route(cx, owner, ordinal, pair.rows(slot, 1).cols(end), term, record.rows(slot, 1))
            cx.issue('add', total, total, term)
    for tile in (term, owner, *records):
        cx.release(tile)
    return total


def _state(cx):
    fields = cx.fields
    active = cx.binary('copy', fields['valid'])
    zero = cx.binary('fill', active, 0.)
    for name in ('pos', 'vel', 'mass', 'density', 'temperature', 'concentration'):
        magnitude = cx.binary('mask_bits', fields[name], 0x7fffffff)
        _require(cx, active, cx.binary('lt', magnitude, float('inf')))
        cx.release(magnitude)
    for name in ('mass', 'density'):
        _require(cx, active, cx.binary('greater', fields[name], zero))
    mass = cx.select(active, fields['mass'], 1.)
    reciprocal = _inverse(cx, cx.select(active, fields['density'], 1.))
    volume = cx.binary('mul', mass, reciprocal)
    clean = [cx.select(active, fields['pos'].cols(axis), 0.) for axis in range(3)]
    phase = cx.select(active, cx.binary('copy', fields['material']), 0.)
    temp, fraction = (cx.select(active, fields[name], 0.) for name in ('temperature', 'concentration'))
    record = _join(cx, *clean, phase, temp, fraction, mass, reciprocal, volume, active)
    return record, active, mass, temp, fraction


def _geometry(cx, left, right):
    op = cx.binary
    radius = cx.fields['smoothing_length']
    square = op('mul', radius)
    fourth = op('mul', square)
    delta = op('sub', right.cols(0, 3), left.cols(0, 3))
    squared = emit_dot3(cx, delta, delta)
    ones = op('fill', squared, 1.)
    inside = op('greater', squared, op('fill', squared, 0.))
    _require(cx, inside, op('greater', op('mul_rows', ones, square), squared))
    for mask in (left.cols(9), right.cols(9), cx.fields['pair_valid']):
        cx.issue('mul', inside, inside, mask)
    ratio = op('mul_rows', squared, _inverse(cx, square))
    scale = op('scale', _inverse(cx, op('mul', fourth, radius)), 945 / (32 * pi))
    weight = op('mul_rows', op('mul', op('sub', ones, ratio)), scale)
    kernel = _scale(cx, cx.select(inside, weight, 0.), delta)
    gap = op('sub', op('mul_rows', ones, radius), _sqrt(cx, squared))
    laplace = op('mul_rows', gap, op('scale', _inverse(cx, op('mul', fourth, square)), 45 / pi))
    return inside, kernel, laplace


def _limits(cx, demand, capacity):
    limited = cx.binary('greater', demand, capacity)
    ratio = cx.binary('mul', capacity, _inverse(cx, cx.select(limited, demand, 1.)))
    return cx.select(limited, ratio, 1.)


def _masked_vector(cx, mask, vector):
    result = cx.binary('fill', vector, 0.)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    cx.release(vector)
    return result


def emit(cx, model=None, constants=()):
    fields, op = cx.fields, cx.binary
    record, active, mass, temp, fraction = _state(cx)
    ordinal = cx.temp(*mass.shape, nl.int32)
    for particle in range(mass.shape[0]):
        row = ordinal.rows(particle, 1)
        cx.issue('fill', row, row, particle)

    def endpoints(values):
        ends = tuple(_gather(cx, values, fields['pair'].cols(end), ordinal) for end in range(2))
        cx.release(values)
        return ends

    def broadcast(value, name):
        return op('mul_rows', value, fields[name])

    def dot(first, second):
        return emit_dot3(cx, first, second)

    left, right = endpoints(record)
    inside, kernel, laplace = _geometry(cx, left, right)
    jumps = op('sub', right.cols(3, 3), left.cols(3, 3))

    def contribution(other):
        return _join(cx, *(_scale(cx, op('mul', other.cols(8), jumps.cols(col)), kernel) for col in range(3)))

    raw = _scatter(cx, ordinal, (contribution(right), contribution(left)))
    gradient = op('copy', raw.cols(0, 3))
    length = _sqrt(cx, dot(gradient, gradient))
    ones = op('fill', mass, 1.)
    interface = op('greater', length, broadcast(ones, 'gradient_threshold'))
    inverse = _inverse(cx, cx.select(interface, length, 1.))
    normal = _masked_vector(cx, interface, _scale(cx, inverse, gradient))

    def tangent(offset):
        field = raw.cols(offset, 3)
        projection = _scale(cx, dot(field, normal), normal)
        return _masked_vector(cx, interface, op('sub', field, projection))

    thermal, solutal = tangent(3), tangent(6)
    traction = op('add', _scale(cx, broadcast(ones, 'temperature_slope'), thermal),
                  _scale(cx, broadcast(ones, 'concentration_slope'), solutal))
    base = op('add', broadcast(ones, 'tension'), broadcast(temp, 'temperature_slope'))
    sigma = cx.select(active, op('add', base, broadcast(fraction, 'concentration_slope')), 0.)
    first, second = endpoints(_join(cx, normal, traction, interface))
    shared = op('mul', inside, op('mul', first.cols(6), second.cols(6)))
    bend = dot(op('sub', first.cols(0, 3), second.cols(0, 3)), kernel)
    bend = cx.select(shared, bend, 0.)
    weight = op('mul', op('mul', left.cols(6), right.cols(6)),
                op('scale', op('add', left.cols(7), right.cols(7)), .5))
    flux = broadcast(op('mul', broadcast(weight, 'dt'), laplace), 'diffusivity')
    request = cx.select(shared, op('mul', flux, jumps.cols(2)), 0.)
    positive = op('greater', request, op('fill', request, 0.))
    take = cx.select(positive, request, 0.)
    give = op('sub', take, request)
    totals = _scatter(cx, ordinal, (_join(cx, op('mul', right.cols(8), bend), give, take),
                                    _join(cx, op('mul', left.cols(8), bend), take, give)))
    curvature = op('copy', totals.cols(0))
    donor = _limits(cx, totals.cols(1), op('mul', mass, fraction))
    receiver = _limits(cx, totals.cols(2), op('mul', mass, op('sub', ones, fraction)))
    start, end = endpoints(_join(cx, op('mul', sigma, curvature), donor, receiver))
    limit_a = cx.select(positive, start.cols(2), start.cols(1))
    limit_b = cx.select(positive, end.cols(1), end.cols(2))
    limit = cx.select(op('greater', limit_a, limit_b), limit_b, limit_a)
    transfer = op('mul', request, limit)
    opposite = cx.select(shared, op('neg', transfer), 0.)

    def mean(offset):
        return op('scale', op('add', first.cols(offset, 3), second.cols(offset, 3)), .5)

    axis, stress = mean(0), mean(3)
    pressure = op('scale', op('add', start.cols(0), end.cols(0)), .5)
    projected = op('sub', _scale(cx, dot(axis, axis), stress), _scale(cx, dot(axis, stress), axis))
    area = op('mul', op('mul', left.cols(8), right.cols(8)), _sqrt(cx, dot(kernel, kernel)))
    signed = op('mul', op('mul', shared, jumps.cols(0)), area)
    push = _masked_vector(cx, inside, _scale(cx, signed, op('add', projected, _scale(cx, pressure, axis))))
    pull = op('neg', push)
    net = _scatter(cx, ordinal, (_join(cx, push, transfer), _join(cx, pull, opposite)))
    force, exchange = op('copy', net.cols(0, 3)), op('copy', net.cols(3))
    inv_mass = _inverse(cx, mass)
    change = op('add', fraction, op('mul', exchange, inv_mass))
    change = cx.select(op('ge', change, 0.), change, 0.)
    change = cx.select(op('le', change, 1.), change, 1.)
    updated = cx.select(op('greater', op('abs', exchange), op('fill', mass, 0.)), change, fields['concentration'])
    step = broadcast(ones, 'dt')
    magnitude = cx.temp(*mass.shape)
    cx.issue('sum_cols', magnitude, op('abs', force))
    moving = op('greater', magnitude, op('fill', mass, 0.))
    cx.issue('mul', moving, moving, op('greater', step, op('fill', mass, 0.)))
    velocity = op('copy', fields['vel'])
    advanced = op('add', velocity, _scale(cx, step, _scale(cx, inv_mass, force)))
    for axis_id in range(3):
        cx.issue('copy_if', velocity.cols(axis_id), advanced.cols(axis_id), moving)
    flag = cx.temp(*interface.shape, nl.int32)
    cx.issue('copy', flag, interface)
    return (gradient, normal, solutal, thermal, traction, force, velocity, flag, curvature, sigma,
            _join(cx, push, pull), updated, exchange, _join(cx, transfer, opposite))


def build(nparticle, nslot, G=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and slot capacities')
    cx = _conv.Context(G)
    integers = ('material', 'valid', 'pair', 'pair_valid')
    for name in BINDING.reads:
        rows = nparticle if name in _PARTICLES else (1 if name in _PARAMS else nslot)
        width = 3 if name in ('pos', 'vel') else (2 if name == 'pair' else 1)
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in integers else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, density, material, temperature, concentration, valid, smoothing_length,
               diffusivity, tension, temperature_slope, concentration_slope, dt, gradient_threshold, pair, pair_valid):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, vel, mass, density, material, temperature, concentration, valid,
                                      smoothing_length, diffusivity, tension, temperature_slope, concentration_slope,
                                      dt, gradient_threshold, pair, pair_valid)):
            nisa.dma_copy(dst=slots[idx], src=source)
        _execute(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    inputs = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], inputs)


def _pack(pos, vel, mass, density, material, temperature, concentration, smoothing_length, diffusivity,
          tension, temperature_slope, concentration_slope, dt, valid, pair, pair_valid, *, gradient_threshold=0):
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    data = SimpleNamespace(nenv=nenv, pos=pos, valid=np.asarray(valid, bool), material=np.asarray(material))
    for name, value in zip(('vel', 'mass', 'density', 'temperature', 'concentration'),
                           (vel, mass, density, temperature, concentration), strict=True):
        setattr(data, name, np.asarray(value, np.float32))
    if data.vel.shape != pos.shape or any(getattr(data, name).shape != pos.shape[:2] for name in _PARTICLES[2:]):
        raise ValueError('particle fields must match pos')
    if data.material.dtype.kind not in 'biu' or any(value not in (0, 1) for value in data.material[data.valid]):
        raise ValueError('expected binary material IDs')
    for name, value in zip(_PARAMS, (smoothing_length, diffusivity, tension, temperature_slope,
                                    concentration_slope, dt, gradient_threshold), strict=True):
        array = np.asarray(value, np.float32)
        if name in ('smoothing_length', 'gradient_threshold') and array.ndim:
            raise ValueError(f'expected scalar {name}')
        if name == 'diffusivity':
            array = np.broadcast_to(array, (1,))
        if (not np.isfinite(array).all() or (name == 'smoothing_length' and array <= 0)
                or (name in ('dt', 'diffusivity', 'gradient_threshold') and any(item < 0 for item in array.flat))):
            raise ValueError(f'invalid {name}')
        setattr(data, name, np.broadcast_to(array, (nenv,)))
    pair, flags = np.asarray(pair), np.asarray(pair_valid, bool)
    if flags.ndim != 2 or len(flags) != nenv or pair.shape != (*flags.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (E,P,2) and pair_valid (E,P)')
    for first, second in pair[flags]:
        if not (0 <= first < count and 0 <= second < count and first != second):
            raise ValueError('enabled pairs require distinct local particle IDs')
    outside = data.valid & ((data.concentration < 0) | (data.concentration > 1))
    for env, particle in zip(*np.nonzero(outside), strict=True):
        index = env, particle
        if (data.mass[index] > 0 and data.density[index] > 0
                and all(np.isfinite(getattr(data, name)[index]).all()
                        for name in ('pos', 'vel', 'mass', 'density', 'temperature', 'concentration'))):
            raise ValueError('active concentrations must be in [0,1]')
    slots = flags.shape[1]
    data.pair = pair if slots else np.zeros((nenv, 1, 2), np.int32)
    data.pair_valid = flags if slots else np.zeros((nenv, 1), bool)
    if not count:
        for name in _PARTICLES:
            value = getattr(data, name)
            setattr(data, name, np.zeros((nenv, 1, *value.shape[2:]), value.dtype))
    return data, count, slots


def _unpack(batches, nenv, count, slots):
    result = {}
    for index, name in enumerate(BINDING.writes):
        tail = (count, 3) if name in _VECTORS else (count,)
        if name == 'pair_force':
            tail = (slots, 2, 3)
        elif name == 'pair_exchange':
            tail = (slots, 2)
        dtype = bool if name == 'interface' else np.float32
        value = np.empty((nenv, *tail), dtype)
        start = 0
        for batch in batches:
            output = batch[index]
            rows = min(nenv - start, output.shape[0] * output.shape[1])
            value[start:start + rows] = output.reshape(-1, *output.shape[2:])[:rows, :tail[0]].reshape(rows, *tail)
            start += rows
        result[name] = value
    return result


def sph_solutal_capillary(pos, vel, mass, density, material, temperature, concentration, smoothing_length,
                          diffusivity, tension, temperature_slope, concentration_slope, dt, valid, pair,
                          pair_valid, *, gradient_threshold=0, G=1):
    """Simulate the standalone float32 operator with environment padding only."""
    data, count, slots = _pack(pos, vel, mass, density, material, temperature, concentration, smoothing_length,
                               diffusivity, tension, temperature_slope, concentration_slope, dt, valid, pair,
                               pair_valid, gradient_threshold=gradient_threshold)
    kernel = build(max(1, count), max(1, slots), G)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return _unpack(batches, data.nenv, count, slots)
