"""One resident SPH frame with shared old-position edges and two transport budgets."""

from itertools import combinations
from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sph_double_diffusion', (
    'pos', 'vel', 'mass', 'valid', 'temperature', 'concentration', 'heat_capacity', 'conductivity',
    'diffusivity', 'reference_density', 'reference_temperature', 'reference_concentration',
    'thermal_expansion', 'solutal_contraction', 'gravity', 'acceleration', 'smoothing_length', 'dt',
    'fixed', 'cumulative_heat', 'cumulative_exchange', 'reset'), (
    'cell', 'particle_id', 'pair', 'pair_valid', 'count', 'overflow', 'active', 'temperature', 'concentration',
    'pair_heat_rate', 'pair_exchange', 'heat_exchange', 'exchange', 'cumulative_heat', 'cumulative_exchange',
    'density_delta', 'buoyancy_acc', 'buoyancy_force', 'acceleration', 'pos', 'vel'))
_ENV = ('diffusivity', 'smoothing_length', 'dt', 'reset', 'count', 'overflow')
_VECTORS = ('pos', 'vel', 'acceleration', 'buoyancy_acc', 'buoyancy_force', 'cell')
_FLAGS = ('valid', 'fixed', 'reset', 'pair_valid', 'active', 'overflow')
_INTS = ('cell', 'particle_id', 'pair', 'count')
_GRID_LEVELS = 24
_OUTSIDE_GRID = 1 << _GRID_LEVELS


def _shape(name, count, capacity):
    if name in _ENV:
        return ()
    if name == 'gravity':
        return (3,)
    if name.startswith('pair'):
        return (capacity,) if name == 'pair_valid' else (capacity, 2)
    return (count, 3) if name in _VECTORS else (count,)


def _seed(cx, value):
    return cx.binary('recip_exact', value)


def _root_seed(cx, value):
    return cx.binary('rsqrt_exact', value)


def _row(tile, index):
    return tile.rows(index, 1)


def _cells(cx, pos, active, radius):
    """Locate all three axes by descending half-open grid blocks, then rank IDs."""
    op = cx.binary
    count = pos.shape[0]
    coordinate = op('fill', pos, 0.)
    widths = cx.temp(1, 3)
    for axis in range(3):
        cx.issue('copy_if', coordinate.cols(axis), pos.cols(axis), active)
        cx.issue('copy', widths.cols(axis), radius)
    width = op('mul_rows', op('fill', pos, 1.), widths)
    local = op('abs', coordinate)
    index = op('fill', pos, 0.)
    for level in reversed(range(_GRID_LEVELS)):
        block = op('scale', width, float(2**level))
        right = op('sub', local, block)
        take = op('ge', right, 0.)
        cx.issue('copy_if', local, right, take)
        next_index = op('offset', index, float(2**level))
        cx.issue('copy_if', index, next_index, take)
        for tile in (block, right, take, next_index):
            cx.release(tile)
    partial = op('greater', local, op('fill', local, 0.))
    signed = cx.select(op('lt', coordinate, 0.), op('neg', op('add', index, partial)), index)
    cells = cx.select(op('greater', width, local), signed, _OUTSIDE_GRID)

    ranks = op('fill', active, 0.)
    for first, second in combinations(range(count), 2):
        left, right = _row(cells, first), _row(cells, second)
        later = op('greater', left.cols(2), right.cols(2))
        for axis in (1, 0):
            larger = op('greater', left.cols(axis), right.cols(axis))
            smaller = op('greater', right.cols(axis), left.cols(axis))
            later = cx.select(op('lt', smaller, .5), cx.select(larger, larger, later), 0.)
        for index, other, after in ((first, second, later), (second, first, op('lt', later, .5))):
            rank = _row(ranks, index)
            cx.issue('add', rank, rank, op('mul', after, _row(active, other)))
    ids = op('fill', active, -1.)
    for index in range(count):
        rank = _row(ranks, index)
        value = op('fill', rank, float(index))
        for slot in range(count):
            hit = op('lt', op('abs', op('offset', rank, -slot)), .5)
            cx.issue('copy_if', _row(ids, slot), value, op('mul', hit, _row(active, index)))
    return cells, ids


def _sum_ends(cx, template, edges, left, right):
    total = cx.binary('fill', template, 0.)
    for index, (first, second) in enumerate(edges):
        for target, values in ((first, left), (second, right)):
            dest = _row(total, target)
            cx.issue('add', dest, dest, _row(values, index))
    return total


def _transport(cx, data, active, free, edges, capacity):
    op = cx.binary
    select = cx.select
    radius = data.smoothing_length
    radius2 = op('mul', radius)
    radius6 = op('mul', op('mul', radius2), radius2)
    coefficient = op('scale', emit_recip(cx, radius6, seed=_seed, steps=0), 45 / pi)
    count = op('fill', radius, 0.)
    pairs = cx.temp(max(capacity, 1), 2)
    flags = cx.temp(max(capacity, 1), 1)
    cx.issue('fill', pairs, pairs, -1.)
    cx.issue('fill', flags, flags, 0.)
    rates = op('fill', pairs, 0.)
    transfers = op('fill', pairs, 0.)
    if not edges:
        zero = op('fill', active, 0.)
        return pairs, flags, count, rates, transfers, zero, zero

    left_ids, right_ids = zip(*edges, strict=True)

    def ends(field):
        return gather_static(cx, field, left_ids), gather_static(cx, field, right_ids)

    def product(field):
        return op('mul', *ends(field))

    def gradient(field):
        left, right = ends(field)
        return op('sub', right, left)

    delta = gradient(data.pos)
    squared = emit_dot3(cx, delta, delta)
    ones = op('fill', squared, 1.)
    inside = op('mul', product(active), op('greater', op('mul_rows', ones, radius2), squared))
    kept = cx.temp(len(edges), 1)
    destinations = []
    for index, edge in enumerate(edges):
        hit = _row(inside, index)
        cx.issue('mul', _row(kept, index), hit, op('lt', count, capacity))
        for slot in range(min(capacity, index + 1)):
            match = op('mul', hit, op('lt', op('abs', op('offset', count, -slot)), .5))
            destinations.append((index, slot, match))
            cx.issue('copy_if', _row(flags, slot), match, match)
            for axis, particle in enumerate(edge):
                cx.issue('copy_if', _row(pairs, slot).cols(axis), op('fill', hit, float(particle)), match)
        count = op('add', count, hit)
    if not capacity:
        zero = op('fill', active, 0.)
        return pairs, flags, count, rates, transfers, zero, zero

    enabled = op('mul', kept, op('lt', product(data.fixed), .5))
    safe = select(op('greater', squared, op('fill', squared, 0.)), squared, 1.)
    distance = op('mul', squared, emit_rsqrt(cx, safe, seed=_root_seed, steps=0))
    gap = op('sub', op('mul_rows', ones, radius), distance)
    laplace = op('mul_rows', select(op('ge', gap, 0.), gap, 0.), coefficient)
    inverse = emit_recip(cx, select(active, data.reference_density, 1.), seed=_seed, steps=0)
    conduct = select(active, data.conductivity, 0.)
    denom = op('add', *ends(conduct))
    harmonic = op('mul', op('scale', product(conduct), 2.),
                  emit_recip(cx, select(op('le', denom, 0.), ones, denom), seed=_seed, steps=0))
    gain = op('mul', harmonic, product(op('mul', data.mass, inverse)))
    heat = select(enabled, op('mul', op('mul', gain, laplace), gradient(data.temperature)), 0.)
    heat_rate = _sum_ends(cx, active, edges, heat, op('neg', heat))

    weight = op('mul', product(data.mass), op('scale', op('add', *ends(inverse)), .5))
    amount = op('mul', op('mul_rows', weight, data.dt), laplace)
    raw = select(enabled, op('mul', op('mul_rows', amount, data.diffusivity), gradient(data.concentration)), 0.)
    positive = op('ge', raw, 0.)
    received = select(positive, raw, 0.)
    given = select(op('lt', raw, 0.), op('neg', raw), 0.)

    def budget(left, right, fraction):
        demand = _sum_ends(cx, active, edges, left, right)
        available = op('mul', data.mass, fraction)
        limited = op('mul', free, op('greater', demand, available))
        inverse = emit_recip(cx, select(limited, demand, 1.), seed=_seed, steps=0)
        return ends(select(limited, op('mul', available, inverse), 1.))

    give_left, give_right = budget(given, received, data.concentration)
    take_left, take_right = budget(received, given, op('sub', op('fill', active, 1.), data.concentration))
    left = select(positive, take_left, give_left)
    right = select(positive, give_right, take_right)
    solute = op('mul', raw, select(op('greater', left, right), right, left))
    exchange = _sum_ends(cx, active, edges, solute, op('neg', solute))
    for output, values in ((rates, heat), (transfers, solute)):
        for index, slot, match in destinations:
            cx.issue('copy_if', _row(output, slot).cols(0), _row(values, index), match)
        nonzero = op('greater', op('abs', output.cols(0)), op('fill', flags, 0.))
        cx.issue('copy_if', output.cols(1), op('neg', output.cols(0)), nonzero)
    return pairs, flags, count, rates, transfers, op('mul_rows', heat_rate, data.dt), exchange


def emit(cx, data, capacity):
    op = cx.binary
    select = cx.select
    count = data.mass.shape[0]
    active = op('copy', data.valid)
    for name in ('pos', 'vel', 'acceleration', 'gravity', 'mass', 'temperature', 'concentration', 'heat_capacity',
                 'conductivity', 'reference_density', 'reference_temperature', 'reference_concentration',
                 'thermal_expansion', 'solutal_contraction'):
        field = getattr(data, name)
        finite = op('lt', op('mask_bits', field, 0x7f800000), float('inf'))
        if field.shape[1] == 3:
            whole = cx.temp(field.shape[0], 1)
            cx.issue('min_cols', whole, finite)
            finite = whole
        active = op('mul_rows' if name == 'gravity' else 'mul', active, finite)
    zero = op('fill', active, 0.)
    for field in (data.mass, data.heat_capacity, data.reference_density):
        active = op('mul', active, op('greater', field, zero))
    active = op('mul', active, op('ge', data.conductivity, 0.))
    free = op('mul', active, op('lt', data.fixed, .5))
    cells, ids = _cells(cx, data.pos, active, data.smoothing_length)
    edges = tuple(combinations(range(count), 2))
    pairs, flags, size, rates, transfers, energy, exchange = _transport(cx, data, active, free, edges, capacity)

    def update(old, change, denominator, clip=False):
        inverse = emit_recip(cx, select(active, denominator, 1.), seed=_seed, steps=0)
        new = op('add', old, op('mul', change, inverse))
        if clip:
            new = select(op('ge', new, 0.), new, 0.)
            new = select(op('le', new, 1.), new, 1.)
        return select(op('mul', free, op('greater', op('abs', change), zero)), new, old)

    def ledger(history, change):
        keep = op('mul_rows', op('fill', active, 1.), op('lt', data.reset, .5))
        previous = select(keep, history, 0.)
        return select(op('greater', op('abs', change), zero), op('add', previous, change), previous)

    temperature = update(data.temperature, energy, data.heat_capacity)
    concentration = update(data.concentration, exchange, data.mass, True)
    thermal = op('mul', data.thermal_expansion, op('sub', temperature, data.reference_temperature))
    solutal = op('mul', data.solutal_contraction, op('sub', concentration, data.reference_concentration))
    fraction = op('sub', solutal, thermal)
    density = select(active, op('mul', data.reference_density, fraction), 0.)
    moving = op('mul_rows', free, op('greater', data.dt, op('fill', data.dt, 0.)))
    buoyancy, force, total, pos, vel = (cx.temp(count, 3) for _ in range(5))
    for axis in range(3):
        gravity = data.gravity.cols(axis)
        safe_gravity = select(op('lt', op('mask_bits', gravity, 0x7f800000), float('inf')), gravity, 0.)
        acc = select(free, op('mul_rows', fraction, safe_gravity), 0.)
        combined = select(free, op('add', data.acceleration.cols(axis), acc), 0.)
        speed = op('add', data.vel.cols(axis), op('mul_rows', combined, data.dt))
        location = op('add', data.pos.cols(axis), op('mul_rows', speed, data.dt))
        cx.issue('copy', buoyancy.cols(axis), acc)
        cx.issue('copy', force.cols(axis), select(free, op('mul', data.mass, acc), 0.))
        cx.issue('copy', total.cols(axis), combined)
        cx.issue('copy', vel.cols(axis), select(moving, speed, data.vel.cols(axis)))
        cx.issue('copy', pos.cols(axis), select(moving, location, data.pos.cols(axis)))
    return (cells, ids, pairs, flags, size, op('ge', size, capacity + 1), active, temperature, concentration,
            rates, transfers, energy, exchange, ledger(data.cumulative_heat, energy),
            ledger(data.cumulative_exchange, exchange), density, buoyancy, force, total, pos, vel)


def build(m=None, G=1, *, count=1, capacity=None):
    if capacity is None:
        capacity = count * (count - 1) // 2
    if type(count) is not int or count < 1 or type(capacity) is not int or capacity < 0:
        raise ValueError('expected positive count and nonnegative capacity')
    if m is not None:
        return m.cache((__name__, G, count, capacity), lambda: build(G=G, count=count, capacity=capacity))
    cx = Context(G)
    inputs = {}
    for name in BINDING.reads:
        shape = _shape(name, count, capacity)
        rows, width = (1, 3) if name == 'gravity' else (shape + (1, 1))[:2]
        inputs[name] = cx.temp(rows, width, nl.int32 if name in _FLAGS else nl.float32)
    outputs = []
    for name, value in zip(BINDING.writes, emit(cx, SimpleNamespace(**inputs), capacity), strict=True):
        if name in _INTS or name in _FLAGS:
            integer = cx.temp(*value.shape, nl.int32)
            cx.issue('copy', integer, value)
            value = integer
        outputs.append(value.slot)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    indices = tuple(outputs)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, valid, temperature, concentration, heat_capacity, conductivity, diffusivity,
               reference_density, reference_temperature, reference_concentration, thermal_expansion,
               solutal_contraction, gravity, acceleration, smoothing_length, dt, fixed, cumulative_heat,
               cumulative_exchange, reset):
        args = (pos, vel, mass, valid, temperature, concentration, heat_capacity, conductivity, diffusivity,
                reference_density, reference_temperature, reference_concentration, thermal_expansion,
                solutal_contraction, gravity, acceleration, smoothing_length, dt, fixed, cumulative_heat,
                cumulative_exchange, reset)
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx in range(len(args)):
            nisa.dma_copy(dst=slots[idx], src=args[idx])
        execute_ops(slots, ops)
        results = []
        for idx in indices:
            output = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[idx])
            results.append(output)
        return tuple(results)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(inputs)], dtypes[:len(inputs)])


def run(pos, vel, mass, valid, temperature, concentration, heat_capacity, conductivity, diffusivity,
        reference_density, reference_temperature, reference_concentration, thermal_expansion, solutal_contraction,
        gravity, acceleration, smoothing_length, capacity, dt, *, fixed=False, cumulative_heat=0,
        cumulative_exchange=0, reset=False, G=1, launch=None):
    """Run one float32 frame. An optional launch(kernel, *batch) supplies a compiled executor."""
    arguments = locals()
    pos = np.asarray(pos)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError('expected float32 pos (env, particle, 3)')
    if not isinstance(capacity, (int, np.integer)) or isinstance(capacity, bool) or capacity < 0:
        raise ValueError('expected nonnegative integer capacity')
    if np.ndim(smoothing_length) or np.ndim(diffusivity):
        raise ValueError('expected scalar smoothing_length and diffusivity')
    if not np.isfinite(smoothing_length) or smoothing_length <= 0 or not np.isfinite(diffusivity) or diffusivity < 0:
        raise ValueError('invalid radius or diffusivity')
    nenv, count = pos.shape[:2]
    fields = {}
    for name in BINDING.reads:
        shape = (nenv, *_shape(name, count, capacity))
        value = np.asarray(arguments[name], bool if name in _FLAGS else np.float32)
        if name in (*_VECTORS, 'mass', 'valid', 'temperature', 'concentration') and value.shape != shape:
            raise ValueError(f'{name} must have shape {shape}')
        fields[name] = np.broadcast_to(value, shape)
    if not (np.isfinite(fields['dt']) & (fields['dt'] >= 0)).all():
        raise ValueError('invalid dt')
    results = {}
    for name in BINDING.writes:
        dtype = np.int64 if name in ('count', 'cell') else np.int32 if name in _INTS else np.float32
        results[name] = np.empty((nenv, *_shape(name, count, capacity)), bool if name in _FLAGS else dtype)
    if not nenv:
        return results
    kernel = build(G=G, count=count, capacity=int(capacity))
    width = 128 * G
    for batch, args in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, **fields))):
        outputs = kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
        for name, output in zip(kernel.writes, outputs, strict=True):
            target = results[name][batch * width:(batch + 1) * width]
            if target.size:
                target[:] = output.reshape(width, *target.shape[1:])[:len(target)]
    if (results['cell'] == _OUTSIDE_GRID).any():
        raise ValueError('active positions must lie within 2**24 cell widths of the origin')
    fractions = fields['concentration'][results['active']]
    if not ((fractions >= 0) & (fractions <= 1)).all():
        raise ValueError('active concentrations must be in [0,1]')
    return results


sph_double_diffusion = run
