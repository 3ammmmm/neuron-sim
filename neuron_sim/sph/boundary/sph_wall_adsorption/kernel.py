"""Dense particle/sample candidates, reversible requests and simultaneous mass commit."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('sph_wall_adsorption',
                  ('pos', 'mass', 'concentration', 'valid', 'boundary_pos', 'boundary_valid', 'wall_id',
                   'inventory', 'capacity', 'smoothing_length', 'adsorption_rate', 'desorption_rate', 'dt'),
                  ('pair_valid', 'particle_amount', 'wall_amount', 'exchange', 'wall_exchange', 'wall_flux',
                   'concentration', 'inventory'))
_INTEGER = {'valid', 'boundary_valid', 'wall_id'}


def _execute(slots, ops):
    for op, dest, left, right in ops:
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if op == 'expand':
            if src.shape[2] != dst.shape[2]:
                src = src.broadcast(2, dst.shape[2])
            if src.shape[3] != dst.shape[3]:
                src = src.broadcast(3, dst.shape[3])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        elif op == 'owner':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _expand(cx, source, shape):
    result = cx.temp(*shape)
    cx.ops.append(('expand', result.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1
    return result


def _sum_samples(cx, values):
    total = cx.temp(values.shape[0], 1)
    cx.issue('sum_cols', total, values)
    return total


def _wall_totals(cx, values, owners):
    per_sample = cx.binary('copy', values.rows(0, 1))
    for particle in range(1, values.shape[0]):
        cx.issue('add', per_sample, per_sample, values.rows(particle, 1))
    totals = cx.temp(len(owners), 1)
    for wall, mask in enumerate(owners):
        terms = cx.binary('mul', per_sample, mask)
        cx.issue('sum_cols', totals.rows(wall, 1), terms)
        cx.release(terms)
    cx.release(per_sample)
    return totals


def _gather(cx, field, owners):
    result = cx.binary('fill', owners[0], 0.)
    for wall, mask in enumerate(owners):
        row = _expand(cx, field.rows(wall, 1), mask.shape)
        cx.issue('copy_if', result, row, mask)
        cx.release(row)
    return result


def _scale(cx, demand, budget):
    limited = cx.binary('greater', demand, budget)
    safe = cx.select(limited, demand, 1.)
    ratio = emit_div(cx, budget, safe)
    result = cx.select(limited, ratio, 1.)
    for tile in (limited, safe, ratio, demand):
        cx.release(tile)
    return result


def _ration(cx, demand, particle_budget, wall_budget, owners):
    particle = _scale(cx, _sum_samples(cx, demand), particle_budget)
    wall = _scale(cx, _wall_totals(cx, demand, owners), wall_budget)
    samples = _gather(cx, wall, owners)
    left = _expand(cx, particle, demand.shape)
    right = _expand(cx, samples, demand.shape)
    tighter = cx.binary('greater', left, right)
    cx.issue('copy_if', left, right, tighter)
    cx.issue('mul', demand, demand, left)
    for tile in (particle, wall, samples, left, right, tighter):
        cx.release(tile)


def _clip(cx, value, upper):
    negative = cx.binary('lt', value, 0.)
    zero = cx.binary('fill', value, 0.)
    cx.issue('copy_if', value, zero, negative)
    excess = cx.binary('greater', value, upper)
    cx.issue('copy_if', value, upper, excess)
    for tile in (negative, zero, excess):
        cx.release(tile)
    return value


def _commit(cx, exchange, mass, fraction, ones):
    magnitude = cx.binary('abs', exchange)
    zero = cx.binary('fill', mass, 0.)
    moving = cx.binary('greater', magnitude, zero)
    _release(cx, magnitude, zero)
    safe_mass = cx.select(moving, mass, 1.)
    delta = emit_div(cx, exchange, safe_mass)
    updated = _clip(cx, cx.binary('add', fraction, delta), ones)
    result = cx.select(moving, updated, fraction)
    _release(cx, moving, safe_mass, delta, updated)
    return result


def emit(cx, model=None, constants=()):
    pos, mass, fraction, valid, boundary, enabled, ids, stock, capacity, radius, attach, release, step = (
        cx.fields[name] for name in BINDING.reads)
    shape = mass.shape[0], ids.shape[1]
    binary = cx.binary
    owners = []
    for wall in range(stock.shape[0]):
        mask = cx.temp(*ids.shape)
        cx.ops.append(('owner', mask.ref(), ids.ref(), wall))
        cx.instructions['Vector'] += 1
        owners.append(mask)

    distance = cx.temp(*shape)
    cx.issue('fill', distance, distance, 0.)
    for axis in range(3):
        delta = _expand(cx, pos.cols(axis), shape)
        sample = _expand(cx, boundary.rows(axis, 1), shape)
        cx.issue('sub', delta, delta, sample)
        cx.issue('mul', delta, delta, delta)
        cx.issue('add', distance, distance, delta)
        cx.release(delta)
        cx.release(sample)
    limit = binary('mul', radius)
    cutoff = _expand(cx, limit, shape)
    active = binary('greater', cutoff, distance)
    zero_mass = binary('fill', mass, 0.)
    positive = binary('greater', mass, zero_mass)
    finite = binary('le', mass, float(np.finfo(np.float32).max))
    usable = binary('mul', positive, finite)
    for flags in (valid, enabled, usable):
        gate = _expand(cx, flags, shape)
        cx.issue('mul', active, active, gate)
        cx.release(gate)
    _release(cx, limit, zero_mass, positive, finite, usable)
    radial = emit_div(cx, distance, cutoff)
    cx.release(distance)
    cx.release(cutoff)
    cx.issue('scale', radial, radial, -1.)
    cx.issue('offset', radial, radial, 1.)
    weight = binary('mul', radial)
    cx.issue('mul', weight, weight, radial)
    cx.release(radial)
    times = _expand(cx, step, shape)
    cx.issue('mul', weight, weight, times)
    cx.release(times)

    room = binary('sub', capacity, stock)
    ones = binary('fill', fraction, 1.)
    complement = binary('sub', ones, fraction)

    def drive(rate, field, reservoir):
        factor = binary('mul_rows', field, rate)
        samples = _gather(cx, reservoir, owners)
        result = _expand(cx, factor, shape)
        other = _expand(cx, samples, shape)
        cx.issue('mul', result, result, other)
        for tile in (factor, samples, other):
            cx.release(tile)
        return result

    forward = drive(attach, fraction, room)
    reverse = drive(release, complement, stock)
    cx.issue('sub', forward, forward, reverse)
    cx.issue('mul', weight, weight, forward)
    cx.release(forward)
    cx.release(reverse)
    request = cx.select(active, weight, 0.)
    cx.release(weight)
    negative = binary('lt', request, 0.)
    opposite = binary('neg', request)
    outgoing = cx.select(negative, opposite, 0.)
    cx.release(opposite)
    incoming = request
    zero = binary('fill', request, 0.)
    cx.issue('copy_if', incoming, zero, negative)
    cx.release(zero)
    cx.release(negative)
    for demand, field, budget in ((incoming, fraction, room), (outgoing, complement, stock)):
        available = binary('mul', mass, field)
        _ration(cx, demand, available, budget, owners)
        cx.release(available)
    _release(cx, complement, room)
    amount = binary('sub', incoming, outgoing)
    cx.release(incoming)
    cx.release(outgoing)
    received = binary('neg', amount)
    exchange = _sum_samples(cx, received)
    wall_exchange = _wall_totals(cx, amount, owners)
    _release(cx, *owners)
    duration = _expand(cx, step, stock.shape)
    zero_time = binary('fill', duration, 0.)
    advancing = binary('greater', duration, zero_time)
    safe_duration = cx.select(advancing, duration, 1.)
    _release(cx, duration, zero_time, advancing)
    flux = emit_div(cx, wall_exchange, safe_duration)
    cx.release(safe_duration)
    updated = _commit(cx, exchange, mass, fraction, ones)
    cx.release(ones)
    inventory = _clip(cx, binary('add', stock, wall_exchange), capacity)
    flags = cx.temp(*shape, nl.int32)
    cx.issue('copy', flags, active)
    cx.release(active)
    outputs = flags, received, amount, exchange, wall_exchange, flux, updated, inventory
    cx.fields.update(zip(BINDING.writes, outputs, strict=True))
    return outputs


def build(nparticle, nsample, nwall, G=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nsample, nwall)):
        raise ValueError('expected positive physical capacities')
    cx = _conv.Context(G)
    sizes = ((nparticle, 3), (nparticle, 1), (nparticle, 1), (nparticle, 1), (3, nsample), (1, nsample),
             (1, nsample), (nwall, 1), (nwall, 1), *((1, 1),) * 4)
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in _INTEGER else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition')

    @nki.jit
    def kernel(pos, mass, concentration, valid, boundary_pos, boundary_valid, wall_id, inventory, capacity,
               smoothing_length, adsorption_rate, desorption_rate, dt):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        inputs = (pos, mass, concentration, valid, boundary_pos, boundary_valid, wall_id, inventory, capacity,
                  smoothing_length, adsorption_rate, desorption_rate, dt)
        for idx, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[idx], src=source)
        _execute(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(sizes)], types)


def _pack(pos, mass, concentration, valid, boundary_pos, boundary_valid, wall_id, inventory, capacity,
          smoothing_length, adsorption_rate, desorption_rate, dt):
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[2] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (E,N,3)')
    nenv, particles = pos.shape[:2]
    mass, concentration, boundary_pos, inventory, capacity = (
        np.asarray(value, np.float32) for value in (mass, concentration, boundary_pos, inventory, capacity))
    valid = np.asarray(valid, bool)
    boundary_valid = np.asarray(boundary_valid, bool)
    wall_id = np.asarray(wall_id)
    if not mass.shape == concentration.shape == valid.shape == pos.shape[:2]:
        raise ValueError('particle fields must match pos')
    active = valid & np.isfinite(pos).all(-1) & np.isfinite(mass) & (mass > 0)
    if not ((concentration[active] >= 0) & (concentration[active] <= 1)).all():
        raise ValueError('active concentration outside [0,1]')
    if (inventory.ndim != 2 or len(inventory) != nenv or inventory.shape != capacity.shape
            or not ((inventory >= 0) & (inventory <= capacity) & np.isfinite(capacity)).all()):
        raise ValueError('expected finite wall reservoirs (E,W) within capacity')
    if (wall_id.ndim != 2 or len(wall_id) != nenv or wall_id.dtype.kind not in 'iu'
            or boundary_valid.shape != wall_id.shape or boundary_pos.shape != (*wall_id.shape, 3)):
        raise ValueError('expected boundary positions, validity and integer wall IDs')
    enabled = boundary_valid & np.isfinite(boundary_pos).all(-1)
    if ((wall_id[enabled] < 0) | (wall_id[enabled] >= inventory.shape[1])).any():
        raise ValueError('invalid wall index')
    params = np.asarray([smoothing_length, adsorption_rate, desorption_rate], np.float32)
    step = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    if (params.shape != (3,) or not np.isfinite(params).all() or params[0] <= 0 or (params[1:] < 0).any()
            or not (np.isfinite(step) & (step >= 0)).all()):
        raise ValueError('expected positive radius and nonnegative rates and steps')

    def physical(array):
        if array.shape[1]:
            return array
        return np.zeros((nenv, 1, *array.shape[2:]), array.dtype)

    data = SimpleNamespace(nenv=nenv, pos=physical(pos), mass=physical(mass), concentration=physical(concentration),
                           valid=physical(valid), boundary_pos=physical(boundary_pos).swapaxes(1, 2),
                           boundary_valid=physical(boundary_valid), wall_id=physical(wall_id),
                           inventory=physical(inventory), capacity=physical(capacity), dt=step)
    for name, value in zip(BINDING.reads[9:12], params, strict=True):
        setattr(data, name, np.broadcast_to(value, (nenv,)))
    return data, (particles, wall_id.shape[1], inventory.shape[1])


def _unpack(chunks, nenv, sizes):
    particles, samples, walls = sizes
    dense = (nenv, particles, samples)
    arrays = {}
    for name, count in zip(BINDING.writes, (None, None, None, particles, walls, walls, particles, walls), strict=True):
        shape = dense if count is None else (nenv, count)
        arrays[name] = np.empty(shape, np.int32 if name == 'pair_valid' else np.float32)
    start = 0
    for chunk in chunks:
        width = chunk[0].shape[0] * chunk[0].shape[1]
        size = min(width, nenv - start)
        for target, source in zip(arrays.values(), chunk, strict=True):
            values = source.reshape(width, *source.shape[2:])[:size]
            target[start:start + size] = (values[:, :particles, :samples] if target.ndim == 3
                                          else values[:, :target.shape[1], 0])
        start += size
    if start != nenv:
        raise ValueError('incomplete physical batches')
    mask = arrays.pop('pair_valid').astype(bool)
    counts = mask.sum((1, 2))
    pair = np.full((nenv, counts.max(initial=0), 2), -1, np.int32)
    valid = np.arange(pair.shape[1]) < counts[:, None]
    _, particle, sample = np.nonzero(mask)
    pair[..., 0][valid] = particle
    pair[..., 1][valid] = sample
    transfer = np.zeros(pair.shape, np.float32)
    transfer[..., 0][valid] = arrays.pop('particle_amount')[mask]
    transfer[..., 1][valid] = arrays.pop('wall_amount')[mask]
    return dict(pair=pair, pair_valid=valid, pair_exchange=transfer, **arrays)


def run(pos, mass, concentration, valid, boundary_pos, boundary_valid, wall_id, inventory, capacity,
        smoothing_length, adsorption_rate, desorption_rate, dt, *, G=1):
    """Run the float32 array interface using NKI simulation, compacting only on readback."""
    data, sizes = _pack(pos, mass, concentration, valid, boundary_pos, boundary_valid, wall_id, inventory, capacity,
                        smoothing_length, adsorption_rate, desorption_rate, dt)
    kernel = build(*(max(1, size) for size in sizes), G=G)
    return _unpack((kernel.simulate_batch(*args) for args in kernel.batches(data)), data.nenv, sizes)
