"""Recover physical SPH pair work and commit particle temperatures in SBUF."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.sph.core.sph_force_accumulate import execute_ops
from neuron_sim.types import Binding

BINDING = Binding('sph_viscous_heat',
                  ('vel', 'pair_force', 'temperature', 'heat_capacity', 'dt', 'valid', 'pair', 'pair_valid'),
                  ('pair_power', 'pair_heat', 'internal_energy_change', 'temperature'))


def _finite(cx, values):
    exponent = cx.binary('mask_bits', values, 0x7f800000)
    cx.issue('le', exponent, exponent, 2.**127)
    result = cx.temp(values.shape[0], 1)
    cx.issue('min_cols', result, exponent)
    cx.release(exponent)
    return result


def _route(cx, owner, ids, target, dest, source):
    cx.ops.append(('sph_match', owner.ref(), ids.ref(), target.ref()))
    cx.ops.append(('sph_select', dest.ref(), source.ref(), owner.ref()))
    cx.instructions['Vector'] += 2


def _gather(cx, ordinal):
    fields = cx.fields
    pair = fields['pair']
    particles, slots = ordinal.shape[0], pair.shape[0]
    state = cx.temp(particles, 5)
    cx.issue('copy', state.cols(0, 3), fields['vel'])
    cx.issue('copy', state.cols(3), fields['heat_capacity'])
    cx.issue('copy', state.cols(4), fields['temperature'])
    finite = _finite(cx, state)
    positive = cx.binary('fill', finite, 0.)
    cx.issue('greater', positive, fields['heat_capacity'], positive)
    cx.issue('mul', finite, finite, positive)
    cx.issue('fill', state.cols(4), state.cols(4), 0.)
    cx.issue('copy_if', state.cols(4), finite, fields['valid'])
    cx.release(finite)
    cx.release(positive)
    owner = cx.temp(slots, 1, nl.int32)
    ends = [cx.temp(slots, 5) for _ in range(2)]
    for end, dest in enumerate(ends):
        cx.issue('fill', dest, dest, 0.)
        for particle in range(particles):
            _route(cx, owner, pair.cols(end), ordinal.rows(particle, 1), dest, state.rows(particle, 1))
    cx.release(state)
    cx.release(owner)
    return ends


def _work(cx, first, second):
    fields = cx.fields
    force, power = fields['pair_force'], fields['pair_power']
    finite = _finite(cx, force)
    active = cx.select(fields['pair_valid'], finite, 0.)
    cx.release(finite)
    for endpoint in (first, second):
        cx.issue('mul', active, active, endpoint.cols(4))
    products = cx.temp(power.shape[0], 3)
    reciprocal = cx.binary('fill', power, 1.)
    for axis in range(3):
        left = cx.select(active, force.cols(axis), 0.)
        right = cx.select(active, force.cols(axis + 3), 0.)
        cx.issue('neg', right, right)
        for lhs, rhs in ((left, right), (right, left)):
            mismatch = cx.binary('greater', lhs, rhs)
            cx.issue('sub', reciprocal, reciprocal, mismatch)
            cx.release(mismatch)
        cx.release(right)
        relative = cx.select(active, second.cols(axis), 0.)
        origin = cx.select(active, first.cols(axis), 0.)
        cx.issue('sub', relative, relative, origin)
        cx.issue('mul', products.cols(axis), left, relative)
        for tile in (left, origin, relative):
            cx.release(tile)
    total = cx.temp(power.shape[0], 1)
    cx.issue('sum_cols', total, products)
    cx.issue('offset', total, total, 0.)
    cx.issue('ge', reciprocal, reciprocal, 1.)
    cx.issue('fill', power, power, -1.)
    cx.issue('copy_if', power, total, reciprocal)
    for tile in (products, total, reciprocal):
        cx.release(tile)
    capacities = [cx.select(active, endpoint.cols(3), 1.) for endpoint in (first, second)]
    cx.release(active)
    denominator = cx.binary('add', *capacities)
    work = cx.binary('mul_rows', power, fields['dt'])
    for end, capacity in enumerate(capacities):
        fraction = emit_div(cx, capacity, denominator)
        cx.issue('mul', fields['pair_heat'].cols(end), work, fraction)
        cx.release(fraction)
        cx.release(capacity)
    cx.release(work)
    cx.release(denominator)


def emit(cx, model, constants):
    fields = cx.fields
    energy, temperature = fields['internal_energy_change'], fields['temperature']
    particles = energy.shape[0]
    ordinal = cx.temp(particles, 1, nl.int32)
    for particle in range(particles):
        row = ordinal.rows(particle, 1)
        cx.issue('fill', row, row, particle)
    first, second = _gather(cx, ordinal)
    _work(cx, first, second)
    cx.release(first)
    cx.release(second)
    owner = cx.temp(particles, 1, nl.int32)
    term = cx.temp(particles, 1)
    cx.issue('fill', energy, energy, 0.)
    for slot in range(fields['pair'].shape[0]):
        for end in range(2):
            target = fields['pair'].rows(slot, 1).cols(end)
            cx.issue('fill', term, term, 0.)
            _route(cx, owner, ordinal, target, term, fields['pair_heat'].rows(slot, 1).cols(end))
            cx.issue('add', energy, energy, term)
    for tile in (term, owner, ordinal):
        cx.release(tile)
    heated = cx.binary('fill', energy, 0.)
    cx.issue('greater', heated, energy, heated)
    capacity = cx.select(heated, fields['heat_capacity'], 1.)
    delta = emit_div(cx, energy, capacity)
    updated = cx.select(heated, temperature, 0.)
    cx.issue('add', updated, updated, delta)
    cx.issue('copy_if', temperature, updated, heated)
    for tile in (updated, delta, capacity, heated):
        cx.release(tile)


def build(nparticle, nslot, G=1):
    """Specialize capacities only; all particle states and edges are runtime data."""
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and pair capacities')
    cx = _conv.Context(G)
    cx.fields.update(vel=cx.temp(nparticle, 3), pair_force=cx.temp(nslot, 6), temperature=cx.temp(nparticle, 1),
                     heat_capacity=cx.temp(nparticle, 1), dt=cx.temp(1, 1), valid=cx.temp(nparticle, 1, nl.int32),
                     pair=cx.temp(nslot, 2, nl.int32), pair_valid=cx.temp(nslot, 1, nl.int32),
                     pair_power=cx.temp(nslot, 1), pair_heat=cx.temp(nslot, 2),
                     internal_energy_change=cx.temp(nparticle, 1))
    emit(cx, None, ())
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(outputs)

    @nki.jit
    def kernel(vel, pair_force, temperature, heat_capacity, dt, valid, pair, pair_valid):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((vel, pair_force, temperature, heat_capacity, dt, valid, pair, pair_valid)):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:inputs], (np.float32,) * 5 + (np.int32,) * 3)


def run(vel, pair_force, temperature, heat_capacity, dt, valid, pair, pair_valid, *, G=1):
    """Run float32 batches. Negative power signals an invalid physical force pair."""
    vel = np.asarray(vel)
    if vel.ndim != 3 or vel.shape[2] != 3 or vel.dtype != np.float32:
        raise ValueError('expected float32 vel (env, particle, 3)')
    nenv, particles = vel.shape[:2]
    temperature, heat_capacity, dt, pair_force = (np.asarray(value, np.float32) for value in
                                                  (temperature, heat_capacity, dt, pair_force))
    valid, pair_valid = np.asarray(valid, bool), np.asarray(pair_valid, bool)
    pair = np.asarray(pair)
    if not temperature.shape == heat_capacity.shape == valid.shape == (nenv, particles):
        raise ValueError('expected particle fields (env, particle)')
    if dt.shape not in ((), (nenv,)) or not all(np.isfinite(step) and step >= 0 for step in dt.flat):
        raise ValueError('expected finite nonnegative scalar or per-environment dt')
    if (pair_valid.ndim != 2 or len(pair_valid) != nenv or pair.shape != (*pair_valid.shape, 2)
            or pair.dtype.kind not in 'iu' or pair_force.shape != (*pair.shape, 3)):
        raise ValueError('expected pair (env, slot, 2), pair_valid (env, slot), pair_force (env, slot, 2, 3)')
    for first, second in pair[pair_valid]:
        if not (0 <= first < particles and 0 <= second < particles and first != second):
            raise ValueError('enabled pairs require distinct local particle IDs')
    slots = pair_valid.shape[1]
    data = SimpleNamespace(nenv=nenv, vel=vel, pair_force=pair_force, temperature=temperature,
                           heat_capacity=heat_capacity, dt=np.broadcast_to(dt, (nenv,)), valid=valid,
                           pair=pair, pair_valid=pair_valid)
    if not particles or not slots:
        for name in ('vel', 'temperature', 'heat_capacity', 'valid', 'pair_force', 'pair', 'pair_valid'):
            field = getattr(data, name)
            if not field.shape[1]:
                setattr(data, name, np.zeros((nenv, 1, *field.shape[2:]), field.dtype))
    kernel = build(max(particles, 1), max(slots, 1), G)
    result = dict(pair_power=np.empty(pair_valid.shape, np.float32), pair_heat=np.empty(pair.shape, np.float32),
                  internal_energy_change=np.empty_like(temperature), temperature=np.empty_like(temperature))
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        start = batch * width
        size = min(width, nenv - start)
        for name, value in zip(kernel.writes, kernel.simulate_batch(*args), strict=True):
            dest = result[name]
            dest[start:start + size] = value.reshape(width, -1, *dest.shape[2:])[:size, :dest.shape[1]]
    if any(power < 0 for power in result['pair_power'].flat):
        raise ValueError('expected opposite, dissipative viscous forces')
    return result
