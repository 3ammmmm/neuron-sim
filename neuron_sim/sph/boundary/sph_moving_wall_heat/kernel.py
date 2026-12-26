"""Resident, synchronous heat sweeps over a moving particle/sample graph."""

from math import isfinite, pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.sph.boundary.sph_wall_heat.kernel import _gather, _reduce, _vector, execute_ops
from neuron_sim.sph.boundary.sph_moving_wall_heat.static import BINDING


def _repeat(cx, source, count):
    rows, width = source.shape
    result = cx.temp(count * rows, width, cx.dtypes[source.slot])
    for index in range(count):
        cx.issue('copy', result.rows(index * rows, rows), source)
    return result


def _network(cx, particle, owner, radius):
    fields = cx.fields
    count = fields['pos'].shape[0]
    position, volume, valid = (_conv.gather_static(cx, fields[name], particle) for name in ('pos', 'volume', 'valid'))
    conductivity, enabled = _gather(cx, owner, fields['wall_conductivity'], fields['wall_valid'])
    boundary = _repeat(cx, fields['boundary_pos'], count)
    cx.issue('sub', position, position, boundary)
    squared = emit_dot3(cx, position, position)
    _release(cx, position, boundary)
    positive = cx.binary('ge', squared, 2.**-149)
    safe = cx.select(positive, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    distance = cx.binary('mul', squared, inverse)
    _release(cx, squared, positive, safe, inverse)
    active = fields['pair_valid']
    cx.issue('lt', active, distance, radius)
    samples = _repeat(cx, fields['boundary_valid'], count)
    for mask in (valid, samples, enabled):
        cx.issue('mul', active, active, mask)
        cx.release(mask)
    gap = cx.binary('fill', distance, radius)
    cx.issue('sub', gap, gap, distance)
    cx.release(distance)
    factor = float(np.float32(45 / pi) / np.float32(radius)**6)
    cx.issue('scale', gap, gap, factor)
    size = _repeat(cx, fields['boundary_volume'], count)
    cx.issue('mul', conductivity, conductivity, volume)
    cx.issue('mul', conductivity, conductivity, size)
    cx.issue('mul', conductivity, conductivity, gap)
    conductance = fields['pair_conductance']
    cx.issue('fill', conductance, conductance, 0.)
    cx.issue('copy_if', conductance, conductivity, active)
    _release(cx, conductivity, volume, size, gap)


def _sum_edges(cx, dst, ids, values, operation='add'):
    if isinstance(ids, tuple):
        cx.issue('fill', dst, dst, 0.)
        _conv.scatter_add_static(cx, dst, ids, values)
    else:
        _reduce(cx, dst, ids, values, operation)


def _relaxation(cx, weight, endpoints):
    largest = cx.temp(1, 1)
    cx.issue('fill', largest, largest, 0.)
    for ids, inverse, heat, _, _ in endpoints:
        _sum_edges(cx, heat, ids, weight)
        degree = cx.binary('mul', heat, inverse)
        for index in range(degree.shape[0]):
            row = degree.rows(index, 1)
            greater = cx.binary('greater', row, largest)
            cx.issue('copy_if', largest, row, greater)
            cx.release(greater)
        cx.release(degree)
    cx.issue('scale', largest, largest, 2.)
    cx.issue('offset', largest, largest, 1.)
    result = emit_recip(cx, largest)
    cx.release(largest)
    return result


def _sweeps(cx, particle, owner, iterations):
    fields = cx.fields
    weight = cx.binary('mul_rows', fields['pair_conductance'], fields['dt'])
    free = cx.binary('lt', fields['wall_fixed'], 1.)
    cx.issue('mul', free, free, fields['wall_valid'])
    fluid_inverse = emit_recip_or(cx, fields['heat_capacity'], fields['valid'], 0.)
    wall_inverse = emit_recip_or(cx, fields['wall_capacity'], free, 0.)
    fluid, wall = fields['temperature'], fields['wall_temperature']
    endpoints = ((particle, fluid_inverse, fields['fluid_heat'], fluid, 'add'),
                 (owner, wall_inverse, fields['wall_heat'], wall, 'sub'))
    relax = _relaxation(cx, weight, endpoints)
    initial = (cx.binary('copy', fluid), cx.binary('copy', wall))
    exchange = fields['pair_heat']
    for _ in range(iterations):
        wall_temp, = _gather(cx, owner, wall)
        fluid_temp = _conv.gather_static(cx, fluid, particle)
        cx.issue('sub', wall_temp, wall_temp, fluid_temp)
        delta = cx.select(fields['pair_valid'], wall_temp, 0.)
        _release(cx, wall_temp, fluid_temp)
        cx.issue('mul', delta, delta, weight)
        cx.issue('sub', delta, delta, exchange)
        cx.issue('mul_rows', delta, delta, relax)
        cx.issue('add', exchange, exchange, delta)
        cx.release(delta)
        for base, (ids, inverse, heat, state, operation) in zip(initial, endpoints, strict=True):
            _sum_edges(cx, heat, ids, exchange, operation)
            change = cx.binary('mul', heat, inverse)
            zero = cx.temp(*change.shape)
            _vector(cx, 'equals_id', zero, change, 0)
            cx.issue('add', state, base, change)
            cx.issue('copy_if', state, base, zero)
            _release(cx, zero, change)
    _release(cx, weight, free, fluid_inverse, wall_inverse, relax, *initial)


def emit(cx, smoothing_length, iterations):
    fields = cx.fields
    count = fields['pos'].shape[0]
    samples = fields['wall_id'].shape[0]
    particle = tuple(index for index in range(count) for _ in range(samples))
    owner = _repeat(cx, fields['wall_id'], count)
    _network(cx, particle, owner, smoothing_length)
    exchange = fields['pair_heat']
    cx.issue('fill', exchange, exchange, 0.)
    if iterations:
        _sweeps(cx, particle, owner, iterations)
    else:
        for name in ('fluid_heat', 'wall_heat'):
            cx.issue('fill', fields[name], fields[name], 0.)
    external = fields['external_heat']
    supply = cx.binary('neg', fields['wall_heat'])
    cx.issue('fill', external, external, 0.)
    cx.issue('copy_if', external, supply, fields['wall_fixed'])
    _release(cx, supply, owner)


def _tails(particles, samples, walls):
    return ([(particles, 3)] + [(particles, 1)] * 4 + [(samples, 3)] + [(samples, 1)] * 3
            + [(walls, 1)] * 5 + [(1, 1)] + [(particles * samples, 1)] * 3
            + [(particles, 1), (walls, 1), (walls, 1)])


def build(nparticle, nsample, nwall, smoothing_length, iterations, G=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nsample, nwall)):
        raise ValueError('expected positive physical capacities')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    radius = np.asarray(smoothing_length, np.float32)
    if radius.shape or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    cx = _conv.Context(G)
    names = BINDING.reads + BINDING.writes[:6]
    for name, tail in zip(names, _tails(nparticle, nsample, nwall), strict=True):
        cx.fields[name] = cx.temp(*tail, nl.int32 if name == 'wall_id' else nl.float32)
    emit(cx, float(radius), int(iterations))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(pos, temperature, heat_capacity, volume, valid, boundary_pos, boundary_volume, boundary_valid,
               wall_id, wall_temperature, wall_capacity, wall_conductivity, wall_fixed, wall_valid, dt):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((pos, temperature, heat_capacity, volume, valid, boundary_pos,
                                        boundary_volume, boundary_valid, wall_id, wall_temperature, wall_capacity,
                                        wall_conductivity, wall_fixed, wall_valid, dt)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name == 'wall_id' else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def _prepare(pos, temperature, heat_capacity, volume, valid, boundary_pos, boundary_volume, boundary_valid,
             wall_id, wall_temperature, wall_capacity, wall_conductivity, wall_fixed, wall_valid, dt):
    inputs = locals().copy()
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.dtype != np.float32 or pos.shape[2] != 3:
        raise ValueError('expected float32 pos (E,N,3)')
    count, particles = pos.shape[:2]
    boundary_shape, wall_shape = np.shape(boundary_pos), np.shape(wall_temperature)
    if len(boundary_shape) != 3 or len(wall_shape) != 2:
        raise ValueError('expected boundary_pos (E,B,3) and wall_temperature (E,W)')
    samples, walls = boundary_shape[1], wall_shape[1]
    data = SimpleNamespace(nenv=count)
    step = np.asarray(dt, np.float32)
    if step.shape not in ((), (count,)) or any(not isfinite(value) or value < 0 for value in step.flat):
        raise ValueError('expected nonnegative finite dt scalar or (E,)')
    inputs['dt'] = np.broadcast_to(step, (count,))
    tails = _tails(particles, samples, walls)[:len(BINDING.reads)]
    for name, (rows, width) in zip(BINDING.reads, tails, strict=True):
        array = np.asarray(inputs[name])
        shape = (count, rows, width) if width == 3 else (count, rows)
        if name == 'dt':
            shape = (count,)
        if array.shape != shape or (name == 'wall_id' and array.dtype.kind not in 'iu'):
            raise ValueError(f'invalid {name}, expected shape {shape}')
        if not rows:
            array = np.zeros((count, 1, *shape[2:]), array.dtype)
        setattr(data, name, array)
    return data, (particles, samples, walls)


def _run(kernel, data, sizes, launch):
    particles, samples, walls = sizes
    tails = [(particles, samples)] * 3 + [(particles,), (walls,), (walls,), (particles,), (walls,)]
    results = {name: np.empty((data.nenv, *tail), bool if name == 'pair_valid' else np.float32)
               for name, tail in zip(kernel.writes, tails, strict=True)}
    width = 128 * kernel.G
    for batch, args in enumerate(kernel.batches(data)):
        for dst, output in zip(results.values(), launch(*args), strict=True):
            chunk = dst[batch * width:(batch + 1) * width]
            chunk[:] = output.reshape(width, -1)[:len(chunk), :chunk.size // len(chunk)].reshape(chunk.shape)
    return results


def sph_moving_wall_heat(pos, temperature, heat_capacity, volume, valid, boundary_pos, boundary_volume,
                         boundary_valid, wall_id, wall_temperature, wall_capacity, wall_conductivity,
                         wall_fixed, wall_valid, dt, smoothing_length, iterations, *, G=1):
    data, sizes = _prepare(pos, temperature, heat_capacity, volume, valid, boundary_pos, boundary_volume,
                           boundary_valid, wall_id, wall_temperature, wall_capacity, wall_conductivity,
                           wall_fixed, wall_valid, dt)
    kernel = build(*(max(1, size) for size in sizes), smoothing_length, iterations, G)
    return _run(kernel, data, sizes, kernel.simulate_batch)
