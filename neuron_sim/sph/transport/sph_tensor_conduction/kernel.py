"""Runtime material frames and conservative SPH heat exchange on neighbor slots."""

from math import isfinite, pi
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
    emit_mat_t_vec,
)
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.sph.core.sph_force_accumulate import execute_ops
from neuron_sim.types import Binding

BINDING = Binding('sph_tensor_conduction',
                  ('pos', 'mass', 'density', 'temperature', 'principal', 'rotation', 'heat_capacity',
                   'smoothing_length', 'dt', 'valid', 'pair', 'pair_valid'),
                  ('tensor', 'pair_conductivity', 'pair_heat_rate', 'heat_rate', 'heat', 'temperature'))


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda context, tile: context.binary('recip_exact', tile), steps=0)


def _require(cx, active, check):
    if check.shape[1] == 1:
        cx.issue('mul', active, active, check)
    else:
        passed = cx.temp(*active.shape)
        cx.issue('min_cols', passed, check)
        cx.issue('mul', active, active, passed)
        cx.release(passed)
    cx.release(check)


def _materials(cx):
    fields = cx.fields
    frame, principal = fields['rotation'], fields['principal']
    active = cx.binary('copy', fields['valid'])
    zero = cx.binary('fill', active, 0.)
    tolerance = 2.**-19
    for name in BINDING.reads[:7]:
        value = fields[name]
        magnitude = cx.binary('mask_bits', value, 0x7fffffff)
        if name == 'rotation':
            _require(cx, active, cx.binary('le', magnitude, 1. + tolerance))
        else:
            _require(cx, active, cx.binary('lt', magnitude, float('inf')))
        cx.release(magnitude)
    for name in ('mass', 'density', 'heat_capacity'):
        _require(cx, active, cx.binary('greater', fields[name], zero))
    _require(cx, active, cx.binary('ge', principal, 0.))
    transposed = emit_mat_t(cx, frame)
    axes = [transposed.cols(3 * index, 3) for index in range(3)]
    for index, axis in enumerate(axes):
        for other in range(index + 1):
            error = emit_dot3(cx, axis, axes[other])
            if index == other:
                cx.issue('offset', error, error, -1.)
            cx.issue('abs', error, error)
            _require(cx, active, cx.binary('le', error, tolerance))
            cx.release(error)
    cross = emit_cross(cx, axes[0], axes[1])
    determinant = emit_dot3(cx, cross, axes[2])
    _require(cx, active, cx.binary('greater', determinant, zero))
    _release(cx, cross, determinant, zero)
    weighted = cx.temp(*frame.shape)
    for row in range(3):
        cx.issue('mul', weighted.cols(3 * row, 3), frame.cols(3 * row, 3), principal)
    tensor = emit_mat_mat(cx, weighted, transposed)
    _release(cx, weighted, transposed)
    invalid = cx.binary('lt', active, 1.)
    zeros = cx.binary('fill', active, 0.)
    for col in range(9):
        cx.issue('copy_if', tensor.cols(col), zeros, invalid)
    _release(cx, invalid, zeros)
    density = cx.select(active, fields['density'], 1.)
    volume = _inverse(cx, density)
    cx.issue('mul', volume, volume, fields['mass'])
    record = _join(cx, fields['pos'], frame, principal, volume, fields['temperature'], active)
    _release(cx, volume, density)
    return tensor, active, record


def _route(cx, owner, indices, target, destination, source):
    cx.ops.append(('sph_match', owner.ref(), indices.ref(), target.ref()))
    cx.ops.append(('sph_select', destination.ref(), source.ref(), owner.ref()))
    cx.instructions['Vector'] += 2


def _gather(cx, record, pair, ordinal):
    result = cx.temp(pair.shape[0], record.shape[1])
    cx.issue('fill', result, result, 0.)
    owner = cx.temp(*pair.shape, nl.int32)
    for particle in range(record.shape[0]):
        _route(cx, owner, pair, ordinal.rows(particle, 1), result, record.rows(particle, 1))
    cx.release(owner)
    return result


def _project(cx, endpoint, direction):
    local = emit_mat_t_vec(cx, endpoint.cols(3, 9), direction)
    cx.issue('mul', local, local)
    projection = emit_dot3(cx, endpoint.cols(12, 3), local)
    cx.release(local)
    return projection


def _harmonic(cx, first, second):
    swap = cx.binary('greater', first, second)
    low = cx.select(swap, second, first)
    high = cx.select(swap, first, second)
    zero = cx.binary('fill', low, 0.)
    positive = cx.binary('greater', high, zero)
    safe = cx.select(positive, high, 1.)
    ratio = _inverse(cx, safe)
    _release(cx, swap, high, zero, positive, safe)
    cx.issue('mul', ratio, ratio, low)
    cx.issue('offset', ratio, ratio, 1.)
    factor = _inverse(cx, ratio)
    cx.issue('scale', factor, factor, 2.)
    cx.issue('mul', low, low, factor)
    _release(cx, ratio, factor)
    return low


def _exchange(cx, first, second):
    radius = cx.fields['smoothing_length']
    delta = cx.binary('sub', second.cols(0, 3), first.cols(0, 3))
    squared = emit_dot3(cx, delta, delta)
    zero = cx.binary('fill', squared, 0.)
    inside = cx.binary('greater', squared, zero)
    safe = cx.select(inside, squared, 1.)
    inverse = emit_rsqrt(cx, safe, seed=lambda context, tile: context.binary('rsqrt_exact', tile), steps=0)
    direction = _scale(cx, inverse, delta)
    distance = cx.binary('mul', squared, inverse)
    _release(cx, delta, squared, zero, safe, inverse)
    gap = cx.binary('fill', distance, 1.)
    cx.issue('mul_rows', gap, gap, radius)
    _require(cx, inside, cx.binary('greater', gap, distance))
    cx.issue('sub', gap, gap, distance)
    cx.release(distance)
    for endpoint in (first, second):
        cx.issue('mul', inside, inside, endpoint.cols(17))
    cx.issue('mul', inside, inside, cx.fields['pair_valid'])
    left, right = _project(cx, first, direction), _project(cx, second, direction)
    mean = _harmonic(cx, left, right)
    conductivity = cx.select(inside, mean, 0.)
    _release(cx, direction, left, right, mean)
    power = cx.binary('mul', radius)
    cx.issue('mul', power, power, radius)
    cx.issue('mul', power, power)
    coefficient = _inverse(cx, power)
    cx.issue('scale', gap, gap, 45 / pi)
    cx.issue('mul_rows', gap, gap, coefficient)
    flow = cx.binary('mul', first.cols(15), second.cols(15))
    cx.issue('mul', flow, flow, conductivity)
    cx.issue('mul', flow, flow, gap)
    difference = cx.binary('sub', second.cols(16), first.cols(16))
    cx.issue('mul', flow, flow, difference)
    _release(cx, power, coefficient, gap, difference)
    magnitude = cx.binary('abs', flow)
    zero = cx.binary('fill', flow, 0.)
    _require(cx, inside, cx.binary('greater', magnitude, zero))
    rates = cx.temp(flow.shape[0], 2)
    cx.issue('fill', rates, rates, 0.)
    cx.issue('copy_if', rates.cols(0), flow, inside)
    cx.issue('neg', flow, flow)
    cx.issue('copy_if', rates.cols(1), flow, inside)
    _release(cx, flow, inside, magnitude, zero)
    return conductivity, rates


def emit(cx, model=None, constants=()):
    fields = cx.fields
    tensor, active, record = _materials(cx)
    pair = fields['pair']
    ordinal = cx.temp(*active.shape, nl.int32)
    for particle in range(record.shape[0]):
        row = ordinal.rows(particle, 1)
        cx.issue('fill', row, row, particle)
    first, second = (_gather(cx, record, pair.cols(end), ordinal) for end in range(2))
    cx.release(record)
    conductivity, rates = _exchange(cx, first, second)
    _release(cx, first, second)
    owner = cx.temp(*active.shape, nl.int32)
    term = cx.temp(*active.shape)
    net = cx.binary('fill', active, 0.)
    for slot in range(pair.shape[0]):
        for end in range(2):
            cx.issue('fill', term, term, 0.)
            _route(cx, owner, ordinal, pair.rows(slot, 1).cols(end), term, rates.rows(slot, 1).cols(end))
            cx.issue('add', net, net, term)
    _release(cx, owner, ordinal, term)
    heat = cx.binary('mul_rows', net, fields['dt'])
    capacity = cx.select(active, fields['heat_capacity'], 1.)
    change = _inverse(cx, capacity)
    cx.issue('mul', change, change, heat)
    cx.issue('add', change, fields['temperature'], change)
    magnitude = cx.binary('abs', heat)
    zero = cx.binary('fill', heat, 0.)
    moving = cx.binary('greater', magnitude, zero)
    updated = cx.select(moving, change, fields['temperature'])
    _release(cx, active, capacity, change, magnitude, zero, moving)
    return tensor, conductivity, rates, net, heat, updated


def build(nparticle, nslot, G=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and slot capacities')
    cx = _conv.Context(G)
    for name, width in zip(BINDING.reads[:7], (3, 1, 1, 1, 3, 9, 1), strict=True):
        cx.fields[name] = cx.temp(nparticle, width)
    cx.fields.update(smoothing_length=cx.temp(1, 1), dt=cx.temp(1, 1), valid=cx.temp(nparticle, 1, nl.int32),
                     pair=cx.temp(nslot, 2, nl.int32), pair_valid=cx.temp(nslot, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(pos, mass, density, temperature, principal, rotation, heat_capacity, smoothing_length, dt,
               valid, pair, pair_valid):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, mass, density, temperature, principal, rotation, heat_capacity,
                                      smoothing_length, dt, valid, pair, pair_valid)):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 9 + (np.int32,) * 3)


def _pack(pos, mass, density, temperature, principal, rotation, heat_capacity, smoothing_length, dt,
          valid, pair, pair_valid):
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    data = SimpleNamespace(nenv=nenv, pos=pos, mass=np.asarray(mass, np.float32),
                           density=np.asarray(density, np.float32), heat_capacity=np.asarray(heat_capacity, np.float32),
                           temperature=np.asarray(temperature, np.float32), principal=np.asarray(principal, np.float32),
                           rotation=np.asarray(rotation, np.float32), valid=np.asarray(valid, bool))
    for name in ('mass', 'density', 'temperature', 'heat_capacity', 'valid'):
        if getattr(data, name).shape != (nenv, count):
            raise ValueError(f'{name} must match pos')
    if data.principal.shape != pos.shape or data.rotation.shape != (*pos.shape, 3):
        raise ValueError('expected three principal values and a 3x3 rotation per particle')
    radius, step = np.asarray(smoothing_length, np.float32), np.asarray(dt, np.float32)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if step.shape not in ((), (nenv,)) or not all(isfinite(value) and value >= 0 for value in step.flat):
        raise ValueError('expected nonnegative finite dt scalar or (env,)')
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
    if not count:
        for name in (*BINDING.reads[:7], 'valid'):
            value = getattr(data, name)
            setattr(data, name, np.zeros((nenv, 1, *value.shape[2:]), value.dtype))
    return data, count, slots


def sph_tensor_conduction(pos, mass, density, temperature, principal, rotation, heat_capacity, smoothing_length, dt,
                          valid, pair, pair_valid, *, G=1):
    """Run the float32 extension, trimming physical padding from all six fields."""
    data, count, slots = _pack(pos, mass, density, temperature, principal, rotation, heat_capacity, smoothing_length,
                               dt, valid, pair, pair_valid)
    kernel = build(max(count, 1), max(slots, 1), G)
    tails = ((count, 3, 3), (slots,), (slots, 2), (count,), (count,), (count,))
    result = {name: np.empty((data.nenv, *tail), np.float32) for name, tail in zip(kernel.writes, tails, strict=True)}
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        start = batch * width
        size = min(width, data.nenv - start)
        for field, output in zip(result.values(), kernel.simulate_batch(*args), strict=True):
            field[start:start + size] = output.reshape(width, -1, *field.shape[2:])[:size, :field.shape[1]]
    return result
