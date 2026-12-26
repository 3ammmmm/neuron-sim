"""Runtime SPH pair transport with shared budgets and post-transport buoyancy."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.sph.core.sph_force_accumulate import execute_ops
from neuron_sim.types import Binding

BINDING = Binding('sph_solutal_buoyancy',
                  ('pos', 'vel', 'mass', 'valid', 'density', 'concentration', 'smoothing_length', 'diffusivity',
                   'pair', 'pair_valid', 'reference_concentration', 'reference_density', 'solutal_coefficient',
                   'gravity', 'acceleration', 'dt'),
                  ('density_delta', 'buoyancy_acc', 'buoyancy_force', 'acceleration', 'pos', 'vel', 'active',
                   'bad_mass', 'concentration', 'pair_exchange', 'exchange'))


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _finite(cx, value):
    exponent = cx.binary('mask_bits', value, 0x7f800000)
    finite = cx.binary('lt', exponent, float('inf'))
    cx.release(exponent)
    if value.shape[1] == 1:
        return finite
    result = cx.temp(value.shape[0], 1)
    cx.issue('min_cols', result, finite)
    cx.release(finite)
    return result


def _masks(cx):
    fields = cx.fields
    mass = fields['mass']
    good = cx.binary('mul', _finite(cx, mass), _positive(cx, mass))
    valid = cx.binary('copy', fields['valid'])
    active = cx.binary('mul', good, valid)
    bad = cx.binary('sub', valid, active)
    for name in ('density', 'reference_density'):
        cx.issue('mul', active, active, _positive(cx, fields[name]))
    for name in ('density', 'reference_density', 'reference_concentration', 'solutal_coefficient',
                 'concentration', 'pos', 'vel', 'acceleration'):
        finite = _finite(cx, fields[name])
        cx.issue('mul', active, active, finite)
        cx.release(finite)
    cx.issue('mul_rows', active, active, _finite(cx, fields['gravity']))
    return active, bad


def _route(cx, operation, dst, source, index):
    cx.ops.append((operation, dst.ref(), source.ref(), index.ref()))
    cx.instructions['Vector'] += 1


def _gather(cx, ordinal, values):
    pair = cx.fields['pair']
    slots = pair.shape[0]
    mask = cx.temp(slots, 1, nl.int32)
    ends = []
    for end in range(2):
        result = [cx.temp(slots, value.shape[1]) for value in values]
        for tile in result:
            cx.issue('fill', tile, tile, 0.)
        for particle in range(ordinal.shape[0]):
            _route(cx, 'sph_match', mask, pair.cols(end), ordinal.rows(particle, 1))
            for tile, value in zip(result, values, strict=True):
                _route(cx, 'sph_select', tile, value.rows(particle, 1), mask)
        ends.append(result)
    cx.release(mask)
    return ends


def _scatter(cx, ordinal, endpoints):
    pair = cx.fields['pair']
    mask = cx.temp(*ordinal.shape, nl.int32)
    term = cx.temp(*ordinal.shape)
    totals = [cx.binary('fill', term, 0.) for _ in endpoints[0]]
    for slot in range(pair.shape[0]):
        for end, values in enumerate(endpoints):
            _route(cx, 'sph_match', mask, ordinal, pair.rows(slot, 1).cols(end))
            for total, value in zip(totals, values, strict=True):
                cx.issue('fill', term, term, 0.)
                _route(cx, 'sph_select', term, value.rows(slot, 1), mask)
                cx.issue('add', total, total, term)
    cx.release(mask)
    cx.release(term)
    return totals


def _flux(cx, ordinal, active, mass, concentration):
    fields = cx.fields
    radius = fields['smoothing_length']
    inverse = emit_recip(cx, cx.select(active, fields['density'], 1.))
    pos = cx.binary('fill', fields['pos'], 0.)
    for axis in range(3):
        cx.issue('copy_if', pos.cols(axis), fields['pos'].cols(axis), active)
    left, right = _gather(cx, ordinal, (pos, mass, inverse, concentration, active))
    delta = cx.binary('sub', left[0], right[0])
    squared = emit_dot3(cx, delta, delta)
    distance = cx.binary('mul', squared, emit_rsqrt(cx, cx.select(_positive(cx, squared), squared, 1.)))
    reach = cx.binary('mul_rows', cx.binary('fill', distance, 1.), radius)
    cx.issue('sub', reach, reach, distance)
    enabled = cx.binary('mul', left[4], right[4])
    enabled = cx.select(fields['pair_valid'], enabled, 0.)
    reach = cx.select(_positive(cx, reach), reach, 0.)
    cube = cx.binary('mul', cx.binary('mul', radius), radius)
    coeff = emit_div(cx, cx.binary('fill', radius, 45 / pi), cx.binary('mul', cube))
    kernel = cx.binary('mul_rows', reach, coeff)
    mean = cx.binary('scale', cx.binary('add', left[2], right[2]), .5)
    flux = cx.binary('mul', cx.binary('mul', left[1], right[1]), mean)
    cx.issue('mul_rows', flux, flux, fields['dt'])
    cx.issue('mul', flux, flux, kernel)
    cx.issue('mul_rows', flux, flux, fields['diffusivity'])
    cx.issue('mul', flux, flux, cx.binary('sub', right[3], left[3]))
    return cx.select(enabled, flux, 0.), enabled


def _budget(cx, demand, capacity):
    limited = cx.binary('greater', demand, capacity)
    ratio = emit_div(cx, capacity, cx.select(limited, demand, 1.))
    return cx.select(limited, ratio, 1.)


def _transport(cx, active):
    fields = cx.fields
    mass = cx.select(active, fields['mass'], 0.)
    old = fields['concentration']
    concentration = cx.select(active, old, 0.)
    ordinal = cx.temp(*mass.shape, nl.int32)
    for particle in range(mass.shape[0]):
        row = ordinal.rows(particle, 1)
        cx.issue('fill', row, row, particle)
    flux, enabled = _flux(cx, ordinal, active, mass, concentration)
    positive = _positive(cx, flux)
    incoming = cx.select(positive, flux, 0.)
    outgoing = cx.binary('sub', incoming, flux)
    give, take = _scatter(cx, ordinal, ((outgoing, incoming), (incoming, outgoing)))
    remaining = cx.binary('sub', cx.binary('fill', old, 1.), concentration)
    ratios = (_budget(cx, give, cx.binary('mul', mass, concentration)),
              _budget(cx, take, cx.binary('mul', mass, remaining)))
    left, right = _gather(cx, ordinal, ratios)
    first = cx.select(positive, left[1], left[0])
    second = cx.select(positive, right[0], right[1])
    limit = cx.select(cx.binary('greater', first, second), second, first)
    pairs = cx.temp(flux.shape[0], 2)
    cx.issue('mul', pairs.cols(0), flux, limit)
    cx.issue('fill', pairs.cols(1), pairs.cols(1), 0.)
    cx.issue('copy_if', pairs.cols(1), cx.binary('neg', pairs.cols(0)), enabled)
    exchange, = _scatter(cx, ordinal, ((pairs.cols(0),), (pairs.cols(1),)))
    change = emit_div(cx, exchange, cx.select(active, mass, 1.))
    updated = cx.binary('add', concentration, change)
    clipped = cx.select(_positive(cx, updated), updated, 0.)
    clipped = cx.select(cx.binary('le', clipped, 1.), clipped, 1.)
    moving = _positive(cx, cx.binary('abs', exchange))
    return cx.select(moving, clipped, old), pairs, exchange


def emit(cx, model, constants):
    """Read resident input tiles and return the eleven fields in binding order."""
    fields = cx.fields
    active, bad = _masks(cx)
    updated, pairs, exchange = _transport(cx, active)
    fraction = cx.binary('sub', updated, fields['reference_concentration'])
    cx.issue('mul', fraction, fraction, fields['solutal_coefficient'])
    density_delta = cx.select(active, cx.binary('mul', fraction, fields['reference_density']), 0.)
    moving = cx.binary('mul_rows', active, _positive(cx, fields['dt']))
    buoyancy, force, total, pos, vel = (cx.temp(*fields['pos'].shape) for _ in range(5))
    for axis in range(3):
        component = cx.binary('mul_rows', fraction, fields['gravity'].cols(axis))
        applied = cx.binary('add', fields['acceleration'].cols(axis), component)
        weighted = cx.binary('mul', component, fields['mass'])
        for dst, value in ((buoyancy, component), (force, weighted), (total, applied)):
            cx.issue('fill', dst.cols(axis), dst.cols(axis), 0.)
            cx.issue('copy_if', dst.cols(axis), value, active)
        for dst, name, rate in ((vel, 'vel', applied), (pos, 'pos', vel.cols(axis))):
            original = fields[name].cols(axis)
            step = cx.binary('mul_rows', cx.select(moving, rate, 0.), fields['dt'])
            cx.issue('copy', dst.cols(axis), original)
            cx.issue('copy_if', dst.cols(axis), cx.binary('add', original, step), moving)
    flags = cx.temp(*active.shape, nl.int32)
    invalid_mass = cx.temp(*bad.shape, nl.int32)
    cx.issue('copy', flags, active)
    cx.issue('copy', invalid_mass, bad)
    return density_delta, buoyancy, force, total, pos, vel, flags, invalid_mass, updated, pairs, exchange


def build(nparticle, nslot, G=1):
    """Specialize capacities only. Even a zero-slot frame uses one disabled physical slot."""
    if nparticle < 1 or nslot < 0:
        raise ValueError('invalid particle or pair capacity')
    cx = conv.Context(G)
    for name in BINDING.reads:
        rows = nparticle
        if name in ('pair', 'pair_valid'):
            rows = max(nslot, 1)
        elif name in ('dt', 'gravity', 'smoothing_length', 'diffusivity'):
            rows = 1
        width = 3 if name in ('pos', 'vel', 'acceleration', 'gravity') else (2 if name == 'pair' else 1)
        dtype = nl.int32 if name in ('valid', 'pair', 'pair_valid') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    outputs = tuple(tile.slot for tile in emit(cx, None, ()))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')

    @nki.jit
    def kernel(pos, vel, mass, valid, density, concentration, smoothing_length, diffusivity, pair, pair_valid,
               reference_concentration, reference_density, solutal_coefficient, gravity, acceleration, dt):
        slots = [nl.ndarray(shapes[idx], dtype=types[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, vel, mass, valid, density, concentration, smoothing_length, diffusivity,
                                      pair, pair_valid, reference_concentration, reference_density, solutal_coefficient,
                                      gravity, acceleration, dt)):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=types[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types[:count])
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:count], dtypes)


def prepare(pos, vel, mass, valid, density, concentration, smoothing_length, diffusivity, pair, pair_valid,
            reference_concentration, reference_density, solutal_coefficient, gravity, acceleration, dt):
    """Pack the fields without deriving distances, participation or budgets on the host."""
    pos = np.asarray(pos)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[2] != 3:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, particles = pos.shape[:2]
    data = SimpleNamespace(nenv=nenv, pos=pos, vel=np.asarray(vel), acceleration=np.asarray(acceleration),
                           valid=np.asarray(valid, bool), mass=np.asarray(mass), density=np.asarray(density),
                           concentration=np.asarray(concentration), pair=np.asarray(pair),
                           pair_valid=np.asarray(pair_valid, bool))
    if not data.vel.shape == data.acceleration.shape == pos.shape:
        raise ValueError('vel and acceleration must match pos')
    if not data.mass.shape == data.valid.shape == data.density.shape == data.concentration.shape == pos.shape[:2]:
        raise ValueError('particle fields must match pos')
    if (data.pair_valid.ndim != 2 or len(data.pair_valid) != nenv or data.pair.dtype.kind not in 'iu'
            or data.pair.shape != (*data.pair_valid.shape, 2)):
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    for first, second in data.pair[data.pair_valid]:
        if first == second or not (0 <= first < particles and 0 <= second < particles):
            raise ValueError('enabled pairs require distinct local particle IDs')
    if not data.pair.shape[1]:
        data.pair = np.zeros((nenv, 1, 2), np.int32)
        data.pair_valid = np.zeros((nenv, 1), bool)
    data.reference_concentration = np.broadcast_to(reference_concentration, data.mass.shape)
    data.reference_density = np.broadcast_to(reference_density, data.mass.shape)
    data.solutal_coefficient = np.broadcast_to(solutal_coefficient, data.mass.shape)
    data.gravity = np.broadcast_to(gravity, (nenv, 3))
    data.dt = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    radius = np.asarray(smoothing_length, np.float32)
    coefficient = np.broadcast_to(np.asarray(diffusivity, np.float32), (1,))
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if not all(np.isfinite(value) and value >= 0 for values in (coefficient, data.dt) for value in values):
        raise ValueError('expected nonnegative finite dt and diffusivity')
    data.smoothing_length = np.broadcast_to(radius, (nenv,))
    data.diffusivity = np.broadcast_to(coefficient, (nenv,))
    return data


def sph_solutal_buoyancy(pos, vel, mass, valid, density, concentration, smoothing_length, diffusivity,
                         pair, pair_valid, reference_concentration, reference_density, solutal_coefficient,
                         gravity, acceleration, dt, *, G=1):
    data = prepare(pos, vel, mass, valid, density, concentration, smoothing_length, diffusivity, pair, pair_valid,
                   reference_concentration, reference_density, solutal_coefficient, gravity, acceleration, dt)
    slots = np.shape(pair)[1]
    leaf = build(data.mass.shape[1], slots, G)
    results = {}
    for name in leaf.writes:
        shape = data.mass.shape
        if name in ('pos', 'vel', 'acceleration', 'buoyancy_acc', 'buoyancy_force'):
            shape = data.pos.shape
        elif name == 'pair_exchange':
            shape = data.pair.shape
        results[name] = np.empty(shape, bool if name in ('active', 'bad_mass') else np.float32)
    width = 128 * G
    for batch, args in enumerate(leaf.batches(data)):
        for name, output in zip(leaf.writes, leaf.simulate_batch(*args), strict=True):
            chunk = results[name][batch * width:(batch + 1) * width]
            chunk[:] = output.reshape(width, *chunk.shape[1:])[:len(chunk)]
    results['pair_exchange'] = results['pair_exchange'][:, :slots]
    return results
