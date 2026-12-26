"""Runtime SPH/PBD thermal contact on resident all-pairs tiles."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('sph_pbd_heat', (
    'pos', 'temperature', 'heat_capacity', 'valid', 'fixed', 'smoothing_length',
    'position', 'node_temperature', 'node_heat_capacity', 'node_valid', 'node_fixed', 'conductance', 'dt'), (
    'neighbor_valid', 'weight', 'pair_heat_rate', 'heat_rate', 'node_heat_rate',
    'temperature', 'node_temperature', 'fixed_heat', 'node_fixed_heat'))


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _endpoint(cx, points, temperature, capacity, valid, fixed, radius=None):
    active = cx.binary('copy', valid)
    for value in (points, temperature, capacity, radius):
        if value is None:
            continue
        finite = cx.binary('mask_bits', value, 0x7f800000)
        cx.issue('lt', finite, finite, float('inf'))
        for col in range(value.shape[1]):
            cx.issue('mul', active, active, finite.cols(col))
        cx.release(finite)
        if value is capacity or value is radius:
            positive = _positive(cx, value)
            cx.issue('mul', active, active, positive)
            cx.release(positive)
    free = cx.binary('lt', fixed, 1.)
    cx.issue('mul', free, free, active)
    safe = cx.select(free, capacity, 1.)
    inverse = emit_recip(cx, safe, seed=_exact, steps=0)
    cx.issue('mul', inverse, inverse, free)
    _release(cx, safe, free)
    return active, inverse


def _totals(cx, edges):
    particles, nodes = edges.shape
    left = cx.temp(particles, 1)
    right = cx.temp(nodes, 1)
    cx.issue('sum_cols', left, edges)
    totals = cx.binary('copy', edges.rows(0, 1))
    for particle in range(1, particles):
        cx.issue('add', totals, totals, edges.rows(particle, 1))
    for node in range(nodes):
        cx.issue('copy', right.rows(node, 1), totals.cols(node))
    cx.release(totals)
    return left, right


def _recover(cx, temperature, inverse, fixed, rate, dt):
    heat = cx.binary('mul_rows', rate, dt)
    reservoir = cx.select(fixed, heat, 0.)
    delta = cx.binary('mul', heat, inverse)
    updated = cx.binary('add', temperature, delta)
    magnitude = cx.binary('abs', delta)
    moving = _positive(cx, magnitude)
    result = cx.select(moving, updated, temperature)
    _release(cx, heat, delta, updated, magnitude, moving)
    return result, reservoir


def emit(cx, pos, temperature, heat_capacity, valid, fixed, smoothing_length,
         position, node_temperature, node_heat_capacity, node_valid, node_fixed, conductance, dt):
    particles, nodes = pos.shape[0], position.shape[0]
    active, inverse = _endpoint(cx, pos, temperature, heat_capacity, valid, fixed, smoothing_length)
    enabled, node_inverse = _endpoint(cx, position, node_temperature, node_heat_capacity, node_valid, node_fixed)
    radius = cx.select(active, smoothing_length, 1.)
    radius2 = cx.binary('mul', radius)
    cx.release(radius)
    reciprocal = emit_recip(cx, radius2, seed=_exact, steps=0)
    flags = cx.temp(particles, nodes, nl.int32)
    weight = cx.temp(particles, nodes)
    coupling = cx.temp(particles, nodes)
    ones = cx.binary('fill', pos, 1.)
    for node in range(nodes):
        delta = cx.binary('mul_rows', ones, position.rows(node, 1))
        cx.issue('sub', delta, pos, delta)
        distance2 = emit_dot3(cx, delta, delta)
        cx.release(delta)
        inside = cx.binary('greater', radius2, distance2)
        cx.issue('mul', inside, inside, active)
        cx.issue('mul_rows', inside, inside, enabled.rows(node, 1))
        cx.issue('copy', flags.cols(node), inside)
        cx.issue('sub', distance2, radius2, distance2)
        cx.issue('mul', distance2, distance2, reciprocal)
        factor = cx.select(inside, distance2, 0.)
        target = weight.cols(node)
        cx.issue('mul', target, factor)
        cx.issue('mul', target, target, factor)
        cx.issue('mul_rows', coupling.cols(node), target, conductance)
        _release(cx, inside, distance2, factor)
    _release(cx, radius2, reciprocal, active, enabled)

    load, node_load = _totals(cx, coupling)
    for total, inv in ((load, inverse), (node_load, node_inverse)):
        cx.issue('mul_rows', total, total, dt)
        cx.issue('mul', total, total, inv)
    limit = cx.temp(particles, nodes)
    difference = cx.temp(particles, nodes)
    for node in range(nodes):
        column = limit.cols(node)
        cx.issue('mul_rows', column, ones.cols(0), node_load.rows(node, 1))
        cx.issue('add', column, column, load)
        diff = difference.cols(node)
        cx.issue('mul_rows', diff, ones.cols(0), node_temperature.rows(node, 1))
        cx.issue('sub', diff, diff, temperature)
    _release(cx, ones, load, node_load)
    saturated = cx.binary('ge', limit, 1.)
    divisor = cx.select(saturated, limit, 1.)
    _release(cx, saturated, limit)
    pair = emit_recip(cx, divisor, seed=_exact, steps=0)
    cx.release(divisor)
    masked = cx.select(flags, difference, 0.)
    cx.issue('mul', pair, coupling, pair)
    cx.issue('mul', pair, pair, masked)
    _release(cx, coupling, difference, masked)
    rate, node_rate = _totals(cx, pair)
    cx.issue('neg', node_rate, node_rate)
    updated, heat = _recover(cx, temperature, inverse, fixed, rate, dt)
    node_updated, node_heat = _recover(cx, node_temperature, node_inverse, node_fixed, node_rate, dt)
    _release(cx, inverse, node_inverse)
    return flags, weight, pair, rate, node_rate, updated, node_updated, heat, node_heat


def build(m=None, G=1, *, particles=1, nodes=1):
    if any(type(size) is not int or size < 1 for size in (particles, nodes)):
        raise ValueError('expected positive particle and node counts')
    if m is not None:
        return m.cache((__name__, G, particles, nodes), lambda: build(G=G, particles=particles, nodes=nodes))
    cx = Context(G)

    def endpoint(size):
        return (cx.temp(size, 3), cx.temp(size, 1), cx.temp(size, 1),
                cx.temp(size, 1, nl.int32), cx.temp(size, 1, nl.int32))

    inputs = (*endpoint(particles), cx.temp(particles, 1), *endpoint(nodes), cx.temp(1, 1), cx.temp(1, 1))
    indices = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(pos, temperature, heat_capacity, valid, fixed, smoothing_length,
               position, node_temperature, node_heat_capacity, node_valid, node_fixed, conductance, dt):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        args = (pos, temperature, heat_capacity, valid, fixed, smoothing_length,
                position, node_temperature, node_heat_capacity, node_valid, node_fixed, conductance, dt)
        for idx in range(len(args)):
            nisa.dma_copy(dst=slots[idx], src=args[idx])
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)], types)


def run(pos, temperature, heat_capacity, valid, fixed, smoothing_length,
        position, node_temperature, node_heat_capacity, node_valid, node_fixed, conductance, dt, *, G=1):
    """Run the standalone float32 array interface in the NKI simulator."""
    pos = np.asarray(pos)
    position = np.asarray(position, np.float32)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError('expected float32 pos (env, particle, 3)')
    if position.ndim != 3 or position.shape[-1] != 3 or len(position) != len(pos):
        raise ValueError('expected position (env, node, 3)')
    nenv, particles = pos.shape[:2]
    nodes = position.shape[1]
    data = SimpleNamespace(nenv=nenv, pos=pos, position=position,
                           smoothing_length=np.broadcast_to(np.asarray(smoothing_length, np.float32), pos.shape[:2]))
    for prefix, points, values in (('', pos, (temperature, heat_capacity, valid, fixed)),
                                   ('node_', position, (node_temperature, node_heat_capacity, node_valid, node_fixed))):
        for field, value, dtype in zip(('temperature', 'heat_capacity', 'valid', 'fixed'), values,
                                       (np.float32, np.float32, bool, bool), strict=True):
            array = np.asarray(value, dtype)
            if array.shape != points.shape[:2]:
                raise ValueError('endpoint shape mismatch')
            setattr(data, prefix + field, array)
    for name, value in (('conductance', conductance), ('dt', dt)):
        array = np.asarray(value, np.float32)
        if array.shape not in ((), (nenv,)) or not (np.isfinite(array) & (array >= 0)).all():
            raise ValueError('expected finite nonnegative scalar or (env,)')
        setattr(data, name, np.broadcast_to(array, (nenv,)))
    pairs = (nenv, particles, nodes)
    outputs = dict(neighbor_valid=np.empty(pairs, bool), weight=np.empty(pairs, np.float32),
                   pair_heat_rate=np.empty(pairs, np.float32), temperature=data.temperature.copy(),
                   node_temperature=data.node_temperature.copy())
    for prefix in ('', 'node_'):
        for name in ('heat_rate', 'fixed_heat'):
            outputs[prefix + name] = np.zeros_like(outputs[prefix + 'temperature'])
    if nenv and particles and nodes:
        kernel = build(G=G, particles=particles, nodes=nodes)
        width = 128 * G
        for batch, args in enumerate(kernel.batches(data)):
            for name, result in zip(kernel.writes, kernel.simulate_batch(*args), strict=True):
                chunk = outputs[name][batch * width:(batch + 1) * width]
                chunk[:] = result.reshape(width, *chunk.shape[1:])[:len(chunk)]
    return outputs
