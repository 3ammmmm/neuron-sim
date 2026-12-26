"""Fixed-slot open boundaries, with a single device transaction per physical batch."""

from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('sph_open_boundary', ('particles', 'planes', 'samples', 'sources', 'control'),
                  ('updated', 'ledger', 'summary'))


def emit(cx, model, constants=()):
    """Rank holes inclusively, then assign disjoint rank intervals in inlet order."""
    capacity, inlets, cycle, planes, width = model
    count = max(1, capacity)
    old, bounds, samples, sources, control = (cx.fields[key] for key in BINDING.reads)
    new, ledger, summary = (cx.fields[key] for key in BINDING.writes)
    op = cx.binary

    def fill(tile, value=0.):
        cx.issue('fill', tile, tile, float(value))
        return tile

    def custom(kind, dest, left, right):
        cx.ops.append((kind, dest.ref(), left.ref(), right.ref()))
        cx.instructions['Vector'] += 1
        return dest

    def expand(tile, rows):
        if tile.shape[0] == rows:
            return tile
        return custom('expand', cx.temp(rows, tile.shape[1]), tile, tile)

    def write(dest, value, mask):
        custom('masked', dest, value, mask)

    def floor(value):
        rounded = cx.temp(*value.shape, nl.int32)
        cx.issue('copy', rounded, value)
        nearest = op('copy', rounded)
        cx.release(rounded)
        return op('sub', nearest, op('greater', nearest, value))

    def remainder(value):
        quotient = floor(op('scale', value, 1. / cycle))
        diff = op('sub', value, op('scale', quotient, float(cycle)))
        diff = op('add', diff, op('scale', op('lt', diff, 0.), float(cycle)))
        return op('sub', diff, op('scale', op('ge', diff, float(cycle)), float(cycle)))

    def increment(dest, digits, amount, base):
        for index in range(digits.shape[1]):
            total = op('add', digits.cols(index), amount)
            if index == 0 and count >= base:
                amount = floor(op('scale', total, 1. / base))
            else:
                amount = op('ge', total, float(base))
            cx.issue('sub', dest.cols(index), total, op('scale', amount, float(base)))

    def flux(records, mask, start):
        mass = fill(cx.temp(count, 1))
        write(mass, records.cols(6), mask)
        velocity = fill(cx.temp(count, 3))
        write(velocity, records.cols(3, 3), mask)
        custom('momentum', velocity, velocity, mass)
        custom('sum_rows', summary.cols(start), mass, mass)
        custom('sum_rows', summary.cols(start + 1, 3), velocity, velocity)
        cx.release(mass)
        cx.release(velocity)

    reset = control.cols(1)
    cleared = expand(reset, count)
    active = op('mul', old.cols(width), op('lt', cleared, .5))
    removed = fill(new.cols(width + 5))
    position = fill(cx.temp(count, 3))
    write(position, old.cols(0, 3), active)
    for index in range(planes):
        plane = bounds.rows(index, 1)
        terms = op('mul_rows', position, plane.cols(0, 3))
        dot = op('add', op('add', terms.cols(0), terms.cols(1)), terms.cols(2))
        beyond = op('greater', dot, expand(plane.cols(3), count))
        write(removed, active, beyond)
    flux(old, removed, 4)
    clear = op('add', removed, cleared)
    cx.issue('copy', new.cols(0, width + 5), old)
    write(new.cols(0, width + 1), fill(cx.temp(1, width + 1)), clear)
    ids = new.cols(width + 1, 4)
    write(ids, fill(cx.temp(1, 4), 65535), clear)
    valid = new.cols(width)
    inlet = fill(new.cols(width + 6), -1)
    free = op('lt', valid, .5) if capacity else fill(cx.temp(1, 1))
    rank = custom('prefix', cx.temp(count, 1), fill(cx.temp(count, 1), 1), free)
    cx.instructions['Vector'] += cx.G - 1
    available = rank.rows(count - 1, 1)
    used = fill(cx.temp(1, 1))
    overflow = fill(summary.cols(12))
    if inlets:
        credit = op('add', sources.cols(1), op('mul_rows', sources.cols(0), control.cols(0)))
        write(credit, fill(cx.temp(1, 1)), reset)
        cx.issue('le', ledger.cols(11), credit, float(2**24))
        demand = floor(credit)
        digits = sources.cols(2, 8)
        phase = fill(cx.temp(inlets, 1))
        for index in range(8):
            weight = pow(256, index, cycle)
            if weight:
                cx.issue('add', phase, phase, op('scale', digits.cols(index), float(weight)))
        phase = remainder(phase)
        emitted = ledger.cols(1)
        for source in range(inlets):
            left = op('sub', available, used)
            want = demand.rows(source, 1)
            take = emitted.rows(source, 1)
            cx.issue('copy', take, want)
            write(take, left, op('greater', want, left))
            offset = op('sub', rank, expand(used, count))
            eligible = op('mul', free, op('ge', offset, 1.))
            birth = op('mul', eligible, op('lt', op('sub', offset, expand(take, count)), .5))
            write(inlet, fill(cx.temp(1, 1), source), birth)
            offset = op('offset', op('mul', offset, birth), -1.)
            sample = remainder(op('add', expand(phase.rows(source, 1), count), offset))
            for index in range(cycle):
                delta = op('offset', sample, -float(index))
                match = op('mul', op('ge', delta, 0.), op('lt', delta, .5))
                write(new.cols(0, width), samples.rows(source * cycle + index, 1), op('mul', match, birth))
            cx.issue('add', used, used, take)
        cx.issue('sub', ledger.cols(0), credit, emitted)
        unmet = ledger.cols(2)
        cx.issue('sub', unmet, demand, emitted)
        custom('sum_rows', overflow, unmet, unmet)
        cx.issue('ge', overflow, overflow, 1.)
        increment(ledger.cols(3, 8), digits, emitted, 256)
        write(ledger.cols(3, 8), fill(cx.temp(1, 8)), reset)
    else:
        fill(ledger)
    born = op('ge', inlet, 0.)
    write(valid, born, born)
    first = control.cols(2, 4)
    assigned = cx.temp(count, 4)
    increment(assigned, expand(first, count), op('mul', born, op('offset', rank, -1.)), 65536)
    write(ids, assigned, born)
    increment(summary.cols(8, 4), first, used, 65536)
    write(summary.cols(8, 4), fill(cx.temp(1, 4)), reset)
    flux(new, born, 0)


def execute_ops(slots, ops):
    for kind, dest, left, right in ops:
        dst = _conv._view(slots, dest)
        data = _conv._view(slots, left)
        if kind == 'prefix':
            free = _conv._view(slots, right)
            for group in range(dst.shape[1]):
                nisa.tensor_tensor_scan(dst=dst[:, group, :, :], data0=data[:, group, :, :],
                                        data1=free[:, group, :, :], initial=0., op0=nl.multiply, op1=nl.add)
        elif kind == 'sum_rows':
            nisa.tensor_reduce(dst=dst, data=data.permute((0, 1, 3, 2)), axis=(3,), op=nl.add,
                               engine=nisa.vector_engine)
        elif kind == 'momentum':
            nisa.tensor_tensor(dst=dst, data1=data, data2=_conv._view(slots, right).broadcast(3, 3),
                               op=nl.multiply, engine=nisa.vector_engine)
        elif kind == 'expand':
            nisa.tensor_copy(dst=dst, src=data.broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
        elif kind == 'masked':
            mask = _conv._view(slots, right).view(nl.uint32)
            if mask.shape[2] != dst.shape[2]:
                mask = mask.broadcast(2, dst.shape[2])
            if data.shape[2] != dst.shape[2]:
                data = data.broadcast(2, dst.shape[2])
            nisa.tensor_copy_predicated(dst=dst, src=data, predicate=mask.broadcast(3, dst.shape[3]))
        else:
            _conv.execute_ops(slots, ((kind, dest, left, right),))


def build(count, inlets, cycle, planes, width=7, G=1):
    cx = _conv.Context(G)
    rows = max(1, count)
    layout = ((rows, width + 5), (max(planes, 1), 4), (max(inlets * cycle, 1), width),
              (max(inlets, 1), 10), (1, 6), (rows, width + 7), (max(inlets, 1), 12), (1, 13))
    names = BINDING.reads + BINDING.writes
    for name, shape in zip(names, layout, strict=True):
        cx.fields[name] = cx.temp(*shape)
    emit(cx, (count, inlets, cycle, planes, width))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(names)

    @nki.jit
    def kernel(particles, bounds, samples, sources, control):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, arg in enumerate((particles, bounds, samples, sources, control)):
            nisa.dma_copy(dst=slots[idx], src=arg)
        execute_ops(slots, ops)
        results = []
        for idx in range(5, 8):
            result = nl.ndarray(shapes[idx], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:5])


def _digits(value, bits=16):
    return np.ascontiguousarray(value[..., None], dtype='<i8').view(f'<u{bits // 8}').astype(np.float32)


def _integer(value, bits=16):
    return value.astype(f'<u{bits // 8}', order='C').view('<i8')[..., 0]


def _pack(fields, names, shape):
    parts = [fields['pos'], fields['vel'], fields['mass'][..., None]]
    for name in names:
        raw = np.ascontiguousarray(fields[name]).view(np.uint8)
        parts.append(raw.reshape(*shape, prod(fields[name].shape[len(shape):]) * fields[name].itemsize))
    return np.concatenate(parts, axis=-1)


def run(state, planes, samples, rate, dt, budget, cursor, next_id, reset=False, *, G=1):
    """Run open-boundary arrays; encode opaque payloads bytewise and counters as exact digits."""
    envs, count = state['valid'].shape
    batch, inlets, cycle = samples['mass'].shape
    slots = (envs, count)
    if batch != envs or (inlets and not cycle) or samples.keys() != state.keys() - {'valid', 'particle_id'}:
        raise ValueError('expected complete inlet records')
    if state['valid'].dtype != bool or state['particle_id'].dtype != np.int64 or state['particle_id'].shape != slots:
        raise ValueError('expected bool valid and int64 particle_id')
    for name, field in samples.items():
        data = state[name]
        if (data.shape[:2] != slots or field.shape != (envs, inlets, cycle) + data.shape[2:]
                or data.dtype != field.dtype or data.dtype.hasobject):
            raise ValueError(f'incompatible sample field: {name}')
    for name in ('pos', 'vel', 'mass'):
        if state[name].dtype != np.float32 or state[name].shape != (slots if name == 'mass' else slots + (3,)):
            raise ValueError('expected float32 positions, velocities and mass')
    planes = np.asarray(planes, np.float32)
    if (planes.ndim != 2 or planes.shape[1] != 4 or not np.isfinite(planes).all()
            or not planes[:, :3].any(axis=1).all()):
        raise ValueError('invalid outlet planes')
    reset = np.broadcast_to(np.asarray(reset, bool), (envs,))
    dt = np.broadcast_to(np.asarray(dt, np.float32), (envs,))
    rate = np.broadcast_to(np.asarray(rate, np.float32), (envs, inlets))
    budget = np.asarray(budget, np.float32)
    cursor, next_id = np.asarray(cursor), np.asarray(next_id)
    if budget.shape != rate.shape or cursor.shape != rate.shape or next_id.shape != (envs,):
        raise ValueError('invalid budget or counter shape')
    if any(value.dtype != np.int64 or (value < 0).any() for value in (cursor, next_id)):
        raise ValueError('expected nonnegative int64 counters')
    if any(not np.isfinite(value).all() or (value < 0).any() for value in (dt, rate, budget)):
        raise ValueError('invalid credit inputs')
    for data, mask in ((state, state['valid'] & ~reset[:, None]), (samples, ~reset)):
        if (any(not np.isfinite(data[key][mask]).all() for key in ('pos', 'vel', 'mass'))
                or (data['mass'][mask] <= 0).any()):
            raise ValueError('expected finite particles with positive mass')
    names = sorted(samples.keys() - {'pos', 'vel', 'mass'})
    records = _pack(state, names, slots)
    width = records.shape[-1]
    particles = np.concatenate((records, state['valid'][..., None], _digits(state['particle_id'])), axis=-1)
    values = _pack(samples, names, (envs, inlets, cycle)).reshape(envs, inlets * cycle, width)
    sources = np.concatenate((rate[..., None], budget[..., None], _digits(cursor, 8)), axis=-1)
    control = np.concatenate((dt[:, None], reset[:, None], _digits(next_id)), axis=-1)
    data = SimpleNamespace(nenv=envs, particles=particles if count else np.zeros((envs, 1, width + 5)), control=control,
                           planes=np.broadcast_to(planes if len(planes) else np.zeros((1, 4)),
                                                  (envs, max(1, len(planes)), 4)),
                           samples=values if inlets else np.zeros((envs, 1, width)),
                           sources=sources if inlets else np.zeros((envs, 1, 10)))
    program = build(count, inlets, cycle, len(planes), width, G)
    updated = np.empty((envs, max(count, 1), width + 7), np.float32)
    ledger = np.empty((envs, max(inlets, 1), 12), np.float32)
    summary = np.empty((envs, 13), np.float32)
    size = 128 * G
    for index, args in enumerate(program.batches(data)):
        for dest, result in zip((updated, ledger, summary), program.simulate_batch(*args), strict=True):
            chunk = dest[index * size:(index + 1) * size]
            chunk[:] = result.reshape(size, *dest.shape[1:])[:len(chunk)]
    updated, ledger = updated[:, :count], ledger[:, :inlets]
    result = dict(pos=updated[..., :3], vel=updated[..., 3:6], mass=updated[..., 6],
                  valid=updated[..., width].astype(bool), particle_id=_integer(updated[..., width + 1:width + 5]))
    start = 7
    for name in names:
        field = state[name]
        end = start + prod(field.shape[2:]) * field.itemsize
        result[name] = updated[..., start:end].astype(np.uint8).copy().view(field.dtype).reshape(field.shape)
        start = end
    cursor, next_id = _integer(ledger[..., 3:11], 8), _integer(summary[:, 8:12])
    if (cursor < 0).any() or (next_id < 0).any():
        raise OverflowError('cursor or particle ID exhausted')
    if not ledger[..., 11].all():
        raise ValueError('budget exceeds consecutive integer precision')
    return dict(state=result, removed=updated[..., -2].astype(bool), inlet=updated[..., -1].astype(np.int64),
                emitted=ledger[..., 1].astype(np.int64), unmet=ledger[..., 2].astype(np.int64),
                overflow=summary[:, 12].astype(bool), budget=ledger[..., 0], cursor=cursor, next_id=next_id,
                mass_in=summary[:, 0], mass_out=summary[:, 4],
                momentum_in=summary[:, 1:4], momentum_out=summary[:, 5:8])
