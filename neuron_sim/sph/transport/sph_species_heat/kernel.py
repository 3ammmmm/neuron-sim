"""Fused species transport, enthalpy mixing and conduction on runtime SPH slots."""

from math import isfinite
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.sph.core import sph_force_accumulate
from neuron_sim.sph.transport.sph_heat_transport import kernel as thermal
from neuron_sim.sph.transport.sph_scalar_transport import kernel as scalar
from neuron_sim.sph.transport.sph_species_heat.static import BINDING


def _finite(cx, value):
    bits = cx.binary('mask_bits', value, 0x7f800000)
    cx.issue('lt', bits, bits, float('inf'))
    return bits


def _all_columns(cx, mask):
    result = cx.temp(mask.shape[0], 1)
    cx.issue('min_cols', result, mask)
    cx.release(mask)
    return result


def _active(cx, fields):
    active = cx.binary('copy', fields['valid'])
    zero = cx.binary('fill', active, 0.)
    for name in ('pos', 'mass', 'density', 'temperature', 'conductivity', 'concentration'):
        value = fields[name]
        good = _finite(cx, value)
        if name in ('mass', 'density'):
            cx.issue('mul', good, good, cx.binary('greater', value, zero))
        if name in ('conductivity', 'concentration'):
            cx.issue('mul', good, good, cx.binary('ge', value, 0.))
        if name == 'concentration':
            cx.issue('mul', good, good, cx.binary('le', value, 1.))
        cx.issue('mul', active, active, _all_columns(cx, good))
    return active


def _broadcast(cx, flag, tile):
    rows, width = tile.shape
    column = scalar._vector(cx, 'expand', cx.temp(rows, 1), flag, 2)
    return column if width == 1 else scalar._expand(cx, column, width)


def _capacity(cx, fraction, mass, specific):
    inventory = cx.binary('mul', fraction, scalar._expand(cx, mass, fraction.shape[1]))
    capacity = cx.temp(mass.shape[0], 1)
    cx.issue('sum_cols', capacity, cx.binary('mul_rows', inventory, specific))
    return inventory, capacity


def _transport(cx, fields, enabled):
    fraction = fields['concentration']
    count, channels = fraction.shape
    mass = cx.select(enabled, fields['mass'], 0.)
    material = cx.select(scalar._expand(cx, enabled, channels), fraction, 0.)
    packed = cx.temp(count, 7 + channels)
    cx.issue('fill', packed, packed, 0.)
    cx.issue('copy_if', packed.cols(0, 3), fields['pos'], scalar._expand(cx, enabled, 3))
    cx.issue('copy', packed.cols(3), mass)
    cx.issue('recip_exact', packed.cols(4), cx.select(enabled, fields['density'], 1.))
    cx.issue('copy', packed.cols(6), enabled)
    cx.issue('copy', packed.cols(7, channels), material)
    ends = [scalar._gather(cx, packed, side) for side in range(2)]
    raw, active = scalar._requests(cx, *ends, channels)
    slots = raw.shape[0]
    demand = cx.temp(count, 2 * channels)
    for particle in range(count):
        signed = scalar._signed(cx, raw, particle)
        both = cx.temp(slots, 2 * channels)
        cx.issue('copy', both.cols(0, channels), signed)
        cx.issue('neg', both.cols(channels, channels), signed)
        scalar._vector(cx, 'positive', both, both, 0.)
        scalar._vector(cx, 'sum_rows', demand.rows(particle, 1), both)
        cx.release(signed)
        cx.release(both)
    budget = cx.binary('fill', demand, 1.)
    space = budget.cols(0, channels)
    cx.issue('sub', space, space, material)
    cx.issue('copy', budget.cols(channels, channels), material)
    cx.issue('mul', budget, budget, scalar._expand(cx, mass, 2 * channels))
    limited = cx.binary('greater', demand, budget)
    ratio = thermal._divide(cx, budget, cx.select(limited, demand, 1.))
    scales = cx.select(limited, ratio, 1.)
    positive = cx.binary('greater', raw, cx.binary('fill', raw, 0.))
    limits = []
    for side in range(2):
        endpoint = scalar._gather(cx, scales, side)
        limits.append(cx.select(positive, endpoint.cols(side * channels, channels),
                                endpoint.cols((1 - side) * channels, channels)))
    scale = scalar._vector(cx, 'minimum', cx.temp(*raw.shape), *limits)
    cx.issue('mul', raw, raw, scale)
    transfers = cx.temp(slots, 2 * channels)
    cx.issue('fill', transfers, transfers, 0.)
    mask = scalar._expand(cx, active, channels)
    cx.issue('copy_if', transfers.cols(0, channels), raw, mask)
    cx.issue('copy_if', transfers.cols(channels, channels), cx.binary('neg', raw), mask)
    net = cx.temp(count, channels)
    for particle in range(count):
        signed = scalar._signed(cx, transfers.cols(0, channels), particle)
        scalar._vector(cx, 'sum_rows', net.rows(particle, 1), signed)
        cx.release(signed)
    cx.issue('add', net, net, cx.binary('fill', net, 0.))
    denominator = scalar._expand(cx, cx.select(enabled, mass, 1.), channels)
    trial = cx.binary('add', material, thermal._divide(cx, net, denominator))
    scalar._vector(cx, 'positive', trial, trial, 0.)
    scalar._vector(cx, 'cap', trial, trial, 1.)
    return cx.select(cx.binary('mask_bits', net, 0x7fffffff), trial, fraction), transfers, net


def _mix(cx, fields, transfers, capacity, enabled):
    fraction, initial = fields['concentration'], fields['temperature']
    count, channels = fraction.shape
    loaded = cx.temp(count, 1)
    cx.issue('sum_cols', loaded, fraction)
    empty = cx.binary('le', loaded, 0.)
    free = cx.binary('lt', fields['fixed'], 1.)
    use_old = cx.binary('lt', cx.binary('mul', empty, free), 1.)
    old = cx.select(cx.binary('mul', enabled, use_old), initial, 0.)
    ends = [scalar._gather(cx, old, side) for side in range(2)]
    incoming = []
    slots = transfers.shape[0]
    excess = cx.temp(slots, 2)
    for side in range(2):
        positive = scalar._vector(cx, 'positive', cx.temp(slots, channels),
                                  transfers.cols(side * channels, channels), 0.)
        received = cx.temp(slots, 1)
        cx.issue('sum_cols', received, cx.binary('mul_rows', positive, fields['specific_heat']))
        donor = ends[1 - side]
        incoming.append(cx.binary('mul', received, donor))
        cx.issue('mul', excess.cols(side), received, cx.binary('sub', donor, ends[side]))
    pair = cx.temp(slots, 2)
    for side in range(2):
        cx.issue('sub', pair.cols(side), incoming[side], incoming[1 - side])
    ledger = cx.temp(count, 2)
    for particle in range(count):
        terms = cx.temp(slots, 2)
        cx.issue('fill', terms, terms, 0.)
        for side in range(2):
            mask = scalar._match(cx, side, particle)
            for axis, source in enumerate((pair, excess)):
                cx.issue('copy_if', terms.cols(axis), source.cols(side), mask)
            cx.release(mask)
        scalar._vector(cx, 'sum_rows', ledger.rows(particle, 1), terms)
        cx.release(terms)
    carried, surplus = (cx.binary('copy', ledger.cols(axis)) for axis in range(2))
    moving = cx.binary('mul', free, enabled)
    cx.issue('mul', moving, moving, cx.binary('greater', capacity, cx.binary('fill', capacity, 0.)))
    change = cx.binary('mask_bits', surplus, 0x7fffffff)
    cx.issue('copy_if', change, empty, empty)
    delta = thermal._divide(cx, surplus, cx.select(moving, capacity, 1.))
    mixed = cx.select(change, cx.binary('add', old, delta), initial)
    return pair, carried, cx.select(fields['fixed'], surplus, 0.), cx.select(moving, mixed, initial)


def _commit(cx, requested, values):
    accepted = cx.binary('copy', requested)
    for value in values:
        good = _all_columns(cx, _finite(cx, value))
        total = scalar._vector(cx, 'sum_rows', cx.temp(1, 1), good)
        cx.issue('ge', total, total, float(value.shape[0]))
        cx.issue('mul', accepted, accepted, total)
        cx.release(total)
        cx.release(good)
    return accepted


def emit(cx):
    fields = cx.fields
    initial, fraction = fields['temperature'], fields['concentration']
    channels = fraction.shape[1]
    active = _active(cx, fields)
    enabled = cx.binary('mul_rows', active, cx.binary('copy', fields['commit']))
    zero = cx.binary('fill', initial, 0.)
    trial, transfers, net = _transport(cx, fields, enabled)
    mass = cx.select(active, fields['mass'], 0.)
    mask = scalar._expand(cx, active, channels)
    inventory, capacity = _capacity(cx, cx.select(mask, trial, 0.), mass, fields['specific_heat'])
    pair_carried, carried, fixed, mixed = _mix(cx, fields, transfers, capacity, enabled)
    conduction = dict(fields, valid=enabled, temperature=mixed, heat_capacity=capacity, boundary_heat_rate=zero)
    start = len(cx.ops)
    rates, rate, final, reservoir = thermal.emit(cx, conduction)
    stop = len(cx.ops)
    pair_heat = cx.binary('mul', rates, _broadcast(cx, fields['dt'], rates))
    heat = cx.binary('mul_rows', rate, fields['dt'])
    cx.issue('add', fixed, fixed, reservoir)
    enthalpy = cx.binary('mul', capacity, cx.select(enabled, final, 0.))
    ledgers = (transfers, net, pair_carried, carried, pair_heat, heat, fixed)
    accepted = _commit(cx, fields['commit'], (*ledgers, inventory, capacity, enthalpy))
    old_inventory, old_capacity = _capacity(cx, cx.select(mask, fraction, 0.), mass, fields['specific_heat'])
    old_energy = cx.binary('mul', old_capacity, cx.select(active, initial, 0.))
    state = []
    for value, old in zip((trial, inventory, capacity, final, enthalpy),
                          (fraction, old_inventory, old_capacity, initial, old_energy), strict=True):
        state.append(cx.select(_broadcast(cx, accepted, value), value, old))
    cleared = [cx.select(_broadcast(cx, accepted, value), value, 0.) for value in ledgers]
    valid = cx.binary('greater', state[2], zero)
    flags = [cx.temp(*flag.shape, nl.int32) for flag in (valid, accepted)]
    cx.issue('mul', flags[0], valid, active)
    cx.issue('copy', flags[1], accepted)
    return (*state, *cleared, *flags), start, stop


def build(nparticle, nslot, nchannel, G=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot, nchannel)):
        raise ValueError('expected positive particle, slot and species capacities')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = nslot if name in ('pair', 'pair_valid') else nparticle
        if name in ('specific_heat', 'diffusivity', 'dt', 'smoothing_length', 'commit'):
            rows = 1
        width = nchannel if name in ('specific_heat', 'diffusivity', 'concentration') else 1
        dtype = nl.int32 if name in ('valid', 'pair', 'pair_valid', 'fixed', 'commit') else nl.float32
        cx.fields[name] = cx.temp(rows, {'pos': 3, 'pair': 2}.get(name, width), dtype)
    results, start, stop = emit(cx)
    outputs = tuple(tile.slot for tile in results)
    shapes, dtypes = tuple(cx.shapes), tuple(cx.dtypes)
    before, conduction, after = tuple(cx.ops[:start]), tuple(cx.ops[start:stop]), tuple(cx.ops[stop:])
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(pos, mass, density, concentration, specific_heat, temperature, conductivity, smoothing_length,
               diffusivity, dt, valid, pair, pair_valid, fixed, commit):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, mass, density, concentration, specific_heat, temperature, conductivity,
                                      smoothing_length, diffusivity, dt, valid, pair, pair_valid, fixed, commit)):
            nisa.dma_copy(dst=slots[idx], src=source)
        scalar.execute_ops(slots, before)
        sph_force_accumulate.execute_ops(slots, conduction)
        scalar.execute_ops(slots, after)
        result = []
        for idx in outputs:
            dest = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[idx])
            result.append(dest)
        return tuple(result)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:inputs])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:inputs], types)


def _pack(pos, mass, density, concentration, specific_heat, temperature, conductivity, smoothing_length,
          diffusivity, dt, valid, pair, pair_valid, fixed, commit=True):
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    fraction = np.asarray(concentration, np.float32)
    if fraction.ndim != 3 or fraction.shape[:2] != pos.shape[:2] or not fraction.shape[2]:
        raise ValueError('expected concentration (env, particle, species)')
    channels = fraction.shape[2]
    specific = np.asarray(specific_heat, np.float32)
    if specific.shape != (channels,) or any(not isfinite(value) or value <= 0 for value in specific):
        raise ValueError('expected finite positive specific heat per species')
    radius = np.asarray(smoothing_length, np.float32)
    step = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    diffusion = np.broadcast_to(np.asarray(diffusivity, np.float32), (channels,))
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing length')
    if any(not isfinite(value) or value < 0 for values in (step, diffusion) for value in values):
        raise ValueError('expected finite nonnegative dt and diffusivity')
    pair, pair_valid = np.asarray(pair), np.asarray(pair_valid, bool)
    if (pair_valid.ndim != 2 or len(pair_valid) != nenv or pair.shape != (*pair_valid.shape, 2)
            or pair.dtype.kind not in 'iu'):
        raise ValueError('expected integer pair (env, slot, 2)')
    if any(not (0 <= left < count and 0 <= right < count and left != right) for left, right in pair[pair_valid]):
        raise ValueError('enabled slots require distinct local particle IDs')
    particles = dict(mass=mass, density=density, temperature=temperature, conductivity=conductivity,
                     valid=valid, fixed=fixed)
    for name, value in particles.items():
        field = np.asarray(value, bool if name in ('valid', 'fixed') else np.float32)
        if field.shape != pos.shape[:2]:
            raise ValueError('particle fields must match pos')
        particles[name] = field if count else np.zeros((nenv, 1), field.dtype)
    if not count:
        pos = np.zeros((nenv, 1, 3), np.float32)
        fraction = np.zeros((nenv, 1, channels), np.float32)
    if not pair_valid.shape[1]:
        pair = np.zeros((nenv, 1, 2), np.int32)
        pair_valid = np.zeros((nenv, 1), bool)
    return SimpleNamespace(nenv=nenv, pos=pos, concentration=fraction, pair=pair, pair_valid=pair_valid,
                           specific_heat=np.broadcast_to(specific, (nenv, channels)), dt=step,
                           diffusivity=np.broadcast_to(diffusion, (nenv, channels)),
                           smoothing_length=np.broadcast_to(radius, (nenv,)),
                           commit=np.broadcast_to(np.asarray(commit, bool), (nenv,)), **particles)


def sph_species_heat(pos, mass, density, concentration, specific_heat, temperature, conductivity,
                     smoothing_length, diffusivity, dt, valid, pair, pair_valid, fixed, commit=True, *, G=1):
    data = _pack(pos, mass, density, concentration, specific_heat, temperature, conductivity,
                 smoothing_length, diffusivity, dt, valid, pair, pair_valid, fixed, commit)
    nenv, count, channels = data.concentration.shape
    slots = data.pair.shape[1]
    kernel = build(count, slots, channels, G)
    result = {}
    for name in kernel.writes:
        shape = (slots, 2) if name.startswith('pair_') else (count,)
        if name in ('concentration', 'inventory', 'exchange', 'pair_exchange'):
            shape += (channels,)
        if name == 'committed':
            shape = ()
        result[name] = np.empty((nenv, *shape), bool if name in ('committed', 'thermal_valid') else np.float32)
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        for name, output in zip(kernel.writes, kernel.simulate_batch(*args), strict=True):
            dest = result[name][batch * width:(batch + 1) * width]
            dest[:] = output.reshape(width, *dest.shape[1:])[:len(dest)]
    for name, value in result.items():
        if name != 'committed':
            result[name] = value[:, :np.shape(pair if name.startswith('pair_') else pos)[1]]
    return result
