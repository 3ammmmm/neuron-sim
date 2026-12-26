"""Resident MPM port transaction. Wide integers travel as exact little-endian base-65536 limbs."""

from collections import namedtuple
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding, make_data_class

_STATE = ('active', 'waiting', 'generation', 'last_step')
BINDING = Binding('mpm_recirculation', _STATE + ('before', 'bounds', 'frames', 'step'),
                  _STATE + ('events', 'flux', 'balance', 'status'))
Data = make_data_class(BINDING.reads + BINDING.writes[4:])
Result = namedtuple('Result', 'state duplicate exit_face entry_face outgoing incoming domain queued external')
Flux = namedtuple('Flux', 'mass momentum scalar')
Balance = namedtuple('Balance', 'mass momentum')


def _digits(value, dtype=np.int64):
    if value.dtype != dtype:
        raise TypeError(f'expected {dtype}')
    return np.ascontiguousarray(value).view(np.uint16).reshape(*value.shape, value.itemsize // 2)


def _integer(value, dtype=np.int64):
    return np.ascontiguousarray(value, np.uint16).view(dtype)[..., 0]


def _pack(*parts):
    shape = parts[0].shape[:2]
    return np.concatenate([part.reshape(*shape, prod(part.shape[2:])) for part in parts], axis=2, dtype=np.float32)


def _record(particles, scalar, identity, *extra):
    return _pack(*particles[:4], _digits(particles.material, np.int32), *particles[5:],
                 scalar, _digits(identity), *extra)


def _validate(layout, state, before, bounds, ports, step):
    domain, identity, queue = state
    size, count = layout.nenv, layout.nparticle
    if layout.dtype != np.float32:
        raise TypeError('expected float32 MPM fields')
    if domain.scalar.ndim != 3 or queue.due.ndim != 2:
        raise ValueError('expected scalar channels and queue rows')

    def check(field, tail, dtype=np.float32):
        if field.dtype != dtype:
            raise TypeError(f'expected {dtype}, got {field.dtype}')
        if field.shape != (size, *tail):
            raise ValueError(f'expected {(size, *tail)}, got {field.shape}')

    capacity = queue.due.shape[1]
    tails = ((3,), (3,), (), (), (), (), (3, 3), (3, 3), domain.particles.history.shape[2:])
    for rows, records, scalar, ids in ((count, domain.particles, domain.scalar, identity),
                                       (capacity, queue.particles, queue.scalar, queue.identity)):
        for name, field, tail in zip(records._fields, records, tails, strict=True):
            check(field, (rows, *tail), {'material': np.int32, 'particle_valid': bool}.get(name, np.float32))
        check(scalar, (rows, domain.scalar.shape[2]))
        check(ids, (rows,), np.int64)
    check(domain.generation, (count,), np.int64)
    check(domain.last_step, (), np.int64)
    check(step, (), np.int64)
    check(before, (count, 3))
    check(bounds, (2, 3))
    check(queue.due, (capacity,), np.int64)
    check(queue.inlet, (capacity,), np.int32)
    check(queue.outlet, (capacity,), np.int32)
    check(queue.momentum, (capacity, 3))
    check(ports.inlet, (6,), np.int32)
    check(ports.delay, (6,), np.int64)
    check(ports.origin, (6, 3))
    check(ports.velocity, (6, 3))
    check(ports.basis, (6, 3, 3))
    if (step < 0).any() or (step < domain.last_step).any() or (domain.generation < 0).any():
        raise ValueError('stale step or negative counter')
    if (ports.delay < 0).any() or (ports.inlet < -1).any() or (ports.inlet >= 6).any():
        raise ValueError('invalid delay or paired face')
    if not np.isfinite(bounds).all() or (bounds[:, 0] >= bounds[:, 1]).any():
        raise ValueError('expected finite ordered box bounds')
    occupied = queue.particles.particle_valid
    if ((queue.due >= 0) != occupied).any() or (occupied & ((queue.inlet < 0) | (queue.inlet >= 6))).any():
        raise ValueError('invalid queued event')
    live = domain.particles.particle_valid
    if (identity[live] < 0).any() or ((queue.identity >= 0) != occupied).any():
        raise ValueError('missing particle identity')
    for env in range(size):
        ids = np.concatenate((identity[env, live[env]], queue.identity[env, occupied[env]]))
        if np.unique(ids).size != ids.size:
            raise ValueError('duplicate particle identity')


def bind(layout, state, before, bounds, ports, step):
    _validate(layout, state, before, bounds, ports, step)
    domain, identity, queue = state
    size, count = layout.nenv, layout.nparticle
    active = _record(domain.particles, domain.scalar, identity)
    waiting = _record(queue.particles, queue.scalar, queue.identity, _digits(queue.due), queue.outlet,
                      queue.inlet, queue.momentum)
    if not waiting.shape[1]:
        waiting = np.zeros((size, 1, active.shape[2] + 9), np.float32)
    frames = _pack(ports.inlet, _digits(ports.delay), ports.origin, ports.velocity, ports.basis)
    return Data(size, np.float32, active, waiting, _digits(domain.generation).astype(np.float32),
                _digits(domain.last_step).astype(np.float32), before, bounds, frames, _digits(step).astype(np.float32),
                np.empty((size, count, 2), np.float32), np.empty((size, 12, 4 + domain.scalar.shape[2]), np.float32),
                np.empty((size, 3, 4), np.float32), np.empty((size, 5), np.float32))


def unpack(state, data):
    """Restore logical field types, rejecting the entire batch on a device overflow."""
    if data.status[:, 2].any():
        raise OverflowError('release step exhausted')
    capacity = state.queue.due.shape[1]
    if (data.status[:, 1] > capacity).any():
        raise ValueError(f'queue needs capacity {int(data.status[:, 1].max())}')
    if data.status[:, 3].any():
        raise OverflowError('slot generation exhausted')
    domain = state.domain
    width = data.active.shape[2]

    def record(rows, template):
        particles = type(template)(rows[..., :3], rows[..., 3:6], rows[..., 6], rows[..., 7],
                                   _integer(rows[..., 8:10], np.int32), rows[..., 10].astype(bool),
                                   rows[..., 11:20].reshape(template.deformation_gradient.shape),
                                   rows[..., 20:29].reshape(template.affine.shape),
                                   rows[..., 29:width-4-domain.scalar.shape[2]].reshape(template.history.shape))
        return particles, rows[..., width-4-domain.scalar.shape[2]:width-4], _integer(rows[..., width-4:width])

    active, scalar, identity = record(data.active, domain.particles)
    updated = type(domain)(active, scalar, _integer(data.generation), _integer(data.last_step))
    rows = data.waiting[:, :capacity]
    queue = type(state.queue)(*record(rows, state.queue.particles), _integer(rows[..., width:width+4]),
                              rows[..., -5].astype(np.int32), rows[..., -4].astype(np.int32), rows[..., -3:])
    flux = tuple(Flux(part[..., 0], part[..., 1:4], part[..., 4:]) for part in np.split(data.flux, 2, axis=1))
    return Result(type(state)(updated, identity, queue), data.status[:, 0].astype(bool),
                  data.events[..., 0].astype(np.int64), data.events[..., 1].astype(np.int32), *flux,
                  *(Balance(row[:, 0], row[:, 1:]) for row in data.balance.transpose(1, 0, 2)))


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'finite':
            nisa.activation(dst=_conv._view(slots, dest), data=_conv._view(slots, left), op=nl.is_finite)
        elif kind == 'all_rows':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, left), axis=(2, 3),
                               op=nl.min, engine=nisa.vector_engine)
        elif kind in ('route', 'scale_by', 'equal'):
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, left)
            other = _conv._view(slots, right)
            if kind == 'route':
                mask = other.view(nl.uint32).broadcast(3, dst.shape[3])
                nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask)
            elif kind == 'scale_by':
                nisa.tensor_tensor(dst=dst, data1=src, data2=other.broadcast(3, dst.shape[3]),
                                   op=nl.multiply, engine=nisa.vector_engine)
            else:
                nisa.tensor_tensor(dst=dst, data1=src, data2=other, op=nl.equal, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _issue(cx, kind, dst, src, other):
    cx.ops.append((kind, dst.ref(), src.ref(), other.ref()))
    cx.instructions['Vector'] += 1
    return dst


def _difference(cx, left, right):
    """Sign of the most significant nonzero digit difference."""
    diff = cx.binary('sub', left, right)
    result = cx.binary('copy', diff.cols(0))
    for col in range(1, 4):
        cx.issue('copy_if', result, diff.cols(col), diff.cols(col))
    return result


def _finite(cx, tile):
    mask = cx.temp(*tile.shape)
    result = cx.temp(1, 1)
    cx.ops.append(('finite', mask.ref(), tile.ref(), None))
    cx.instructions['Scalar'] += 1
    cx.ops.append(('all_rows', result.ref(), mask.ref(), None))
    cx.instructions['Vector'] += 1
    cx.release(mask)
    return result


def _add64(cx, left, right):
    total = cx.binary('add', left, right)
    for col in range(3):
        low, high = total.cols(col), total.cols(col + 1)
        carry = cx.binary('ge', low, 65536.)
        cx.issue('add', high, high, carry)
        cx.issue('copy_if', low, cx.binary('offset', low, -65536.), carry)
    return total, cx.binary('ge', total.cols(3), 32768.)


def _departure(cx, slot, fresh, width):
    fields, op = cx.fields, cx.binary
    active, frames, bounds = fields['active'].rows(slot, 1), fields['frames'], fields['bounds']
    before = fields['before'].rows(slot, 1)
    inside = op('mul', fresh, active.cols(10))
    for side in range(2):
        delta = op('sub', bounds.rows(side, 1), before) if side else op('sub', before, bounds.rows(side, 1))
        within = op('ge', delta, 0.)
        for axis in range(3):
            inside = op('mul', inside, within.cols(axis))

    face = op('fill', fresh, -1.)
    distance, travel = op('fill', fresh, 2.), op('fill', fresh, 1.)
    source = op('fill', frames.rows(0, 1), 0.)
    for index in reversed(range(6)):
        axis, side = divmod(index, 2)
        plane = bounds.rows(side, 1).cols(axis)
        start, end = before.cols(axis), active.cols(axis)
        crossed = op('greater', end, plane) if side else op('greater', plane, end)
        gap = op('sub', plane, start) if side else op('sub', start, plane)
        span = op('sub', end, start) if side else op('sub', start, end)
        delta = op('sub', op('mul', gap, travel), op('mul', span, distance))
        frame = frames.rows(index, 1)
        opened = op('ge', frame.cols(0), 0.)
        nearer = cx.select(opened, op('le', delta, 0.), op('lt', delta, 0.))
        take = op('mul', crossed, nearer)
        cx.issue('copy_if', distance, gap, take)
        cx.issue('copy_if', travel, span, take)
        cx.issue('copy_if', face, cx.select(opened, op('fill', fresh, float(index)), -1.), take)
        _issue(cx, 'route', source, frame, take)
    face = cx.select(inside, face, -1.)
    leaving = op('ge', face, 0.)
    target = op('fill', source, 0.)
    for index in range(6):
        match = _issue(cx, 'equal', cx.temp(1, 1), source.cols(0), op('fill', fresh, float(index)))
        _issue(cx, 'route', target, frames.rows(index, 1), match)
    rotation = _math.emit_mat_mat(cx, target.cols(11, 9), _math.emit_mat_t(cx, source.cols(11, 9)))
    mapped = cx.temp(1, width + 9)
    cx.issue('copy', mapped.cols(0, width), active)
    for offset in (0, 3):
        relative = op('sub', active.cols(offset, 3), source.cols(5 + offset, 3))
        cx.issue('add', mapped.cols(offset, 3), target.cols(5 + offset, 3), _math.emit_mat_vec(cx, rotation, relative))
    due, overflow = _add64(cx, fields['step'], source.cols(1, 4))
    cx.issue('copy', mapped.cols(width, 4), due)
    cx.issue('copy', mapped.cols(width + 4), face)
    cx.issue('copy', mapped.cols(width + 5), source.cols(0))
    _issue(cx, 'scale_by', mapped.cols(width + 6, 3), active.cols(3, 3), active.cols(6))
    free = op('mul', fresh, op('le', op('sub', active.cols(10), leaving), 0.))
    return mapped, leaving, free, op('mul', overflow, leaving)


def _flux(cx, row, face, start, scalar, width):
    op = cx.binary
    amounts = cx.temp(1, 4 + scalar)
    cx.issue('copy', amounts.cols(0), row.cols(6))
    _issue(cx, 'scale_by', amounts.cols(1, 3), row.cols(3, 3), row.cols(6))
    if scalar:
        _issue(cx, 'scale_by', amounts.cols(4, scalar), row.cols(width - 4 - scalar, scalar), row.cols(6))
    for index in range(6):
        hit = _issue(cx, 'equal', cx.temp(1, 1), face, op('fill', face, float(index)))
        dst = cx.fields['flux'].rows(start + index, 1)
        _issue(cx, 'route', dst, op('add', dst, amounts), hit)
    return amounts.cols(0, 4)


def emit(cx, capacity, nscalar):
    fields, op = cx.fields, cx.binary
    active, waiting, generation = fields['active'], fields['waiting'], fields['generation']
    count, width = active.shape
    step = fields['step']
    zero = op('fill', step.cols(0), 0.)
    one = op('fill', zero, 1.)
    fresh = op('ge', op('abs', _difference(cx, step, fields['last_step'])), 1.)
    status = fields['status']
    cx.issue('fill', status, status, 0.)
    cx.issue('sub', status.cols(0), one, fresh)
    pool = [waiting.rows(index, 1) for index in range(capacity)]
    valid = [row.cols(10) for row in pool]
    holes = []
    for slot in range(count):
        mapped, leaving, free, overflow = _departure(cx, slot, fresh, width)
        pool.append(mapped)
        valid.append(leaving)
        holes.append(free)
        cx.issue('add', status.cols(2), status.cols(2), overflow)

    ranks = [op('copy', zero) for row in pool]
    eligible, total = zero, zero
    for index, row in enumerate(pool):
        due = row.cols(width, 4)
        ready = op('le', _difference(cx, due, step), 0.)
        eligible = op('add', eligible, op('mul', ready, valid[index]))
        total = op('add', total, valid[index])
        for prior in range(index):
            earlier = op('lt', _difference(cx, due, pool[prior].cols(width, 4)), 0.)
            cx.issue('add', ranks[prior], ranks[prior], op('mul', earlier, valid[index]))
            cx.issue('add', ranks[index], ranks[index], cx.select(earlier, zero, valid[prior]))

    empty = cx.temp(1, width + 9)
    cx.issue('fill', empty, empty, 0.)
    for part, fill in ((empty.cols(width - 4, 8), 65535.), (empty.cols(width + 4, 2), -1.)):
        cx.issue('fill', part, part, fill)

    def pick(rank, allowed):
        result = op('copy', empty)
        for key, row, present in zip(ranks, pool, valid, strict=True):
            match = _issue(cx, 'equal', cx.temp(1, 1), key, rank)
            _issue(cx, 'route', result, row, op('mul', match, op('mul', allowed, present)))
        return result

    balance = fields['balance']
    for target in (balance, fields['flux']):
        cx.issue('fill', target, target, 0.)
    updated, generations = op('copy', active), op('copy', generation)
    served = zero
    for slot, free in enumerate(holes):
        claim = op('mul', free, op('greater', eligible, served))
        arrival = pick(served, claim)
        served = op('add', served, claim)
        row = updated.rows(slot, 1)
        _issue(cx, 'route', row, arrival.cols(0, width), free)
        increment = op('fill', step, 0.)
        cx.issue('copy', increment.cols(0), claim)
        next_gen, overflow = _add64(cx, generation.rows(slot, 1), increment)
        cx.issue('copy', generations.rows(slot, 1), next_gen)
        cx.issue('add', status.cols(3), status.cols(3), overflow)
        events = fields['events'].rows(slot, 1)
        cx.issue('copy', events.cols(0), pool[capacity + slot].cols(width + 4))
        cx.issue('copy', events.cols(1), arrival.cols(width + 5))
        _flux(cx, active.rows(slot, 1), events.cols(0), 0, nscalar, width)
        current = _flux(cx, row, events.cols(1), 6, nscalar, width)
        domain = balance.rows(0, 1)
        _issue(cx, 'route', domain, op('add', domain, current), row.cols(10))
        impulse = balance.rows(2, 1).cols(1, 3)
        change = op('sub', current.cols(1, 3), arrival.cols(width + 6, 3))
        _issue(cx, 'route', impulse, op('add', impulse, change), claim)
    pending = op('sub', total, served)
    cx.issue('copy', status.cols(1), pending)
    retained = op('copy', waiting)
    for index in range(capacity):
        row = pick(op('offset', served, float(index)), one)
        cx.issue('copy', retained.rows(index, 1), row)
        inventory = balance.rows(1, 1)
        cx.issue('add', inventory.cols(0), inventory.cols(0), row.cols(6))
        cx.issue('add', inventory.cols(1, 3), inventory.cols(1, 3), row.cols(width + 6, 3))
    commit = op('le', op('add', status.cols(2), status.cols(3)), 0.)
    commit = op('mul', commit, op('le', pending, float(capacity)))
    for dst, src in ((active, updated), (waiting, retained), (generation, generations), (fields['last_step'], step)):
        for index in range(dst.shape[0]):
            _issue(cx, 'route', dst.rows(index, 1), src.rows(index, 1), commit)
    good = one
    for tile in (active, waiting, balance, fields['flux']):
        good = op('mul', good, _finite(cx, tile))
    cx.issue('sub', status.cols(4), one, good)


def build(m=None, G=1, *, nparticle=None, capacity=None, nhistory=1, nscalar=1):
    if nparticle is None:
        nparticle = m.nparticle
    if capacity is None:
        capacity = nparticle
    if m is not None and hasattr(m, 'cache'):
        return m.cache((__name__, G, nparticle, capacity, nhistory, nscalar), lambda: build(
            G=G, nparticle=nparticle, capacity=capacity, nhistory=nhistory, nscalar=nscalar))
    if nparticle < 1 or min(capacity, nhistory, nscalar) < 0:
        raise ValueError('invalid port dimensions')
    cx = _conv.Context(G)
    width = 33 + nhistory + nscalar
    tails = ((nparticle, width), (max(1, capacity), width + 9), (nparticle, 4), (1, 4),
             (nparticle, 3), (2, 3), (6, 20), (1, 4), (nparticle, 2), (12, 4 + nscalar), (3, 4), (1, 5))
    for name, shape in zip(BINDING.reads + BINDING.writes[4:], tails, strict=True):
        cx.fields[name] = cx.temp(*shape)
    emit(cx, capacity, nscalar)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(active, waiting, generation, last_step, before, bounds, frames, step):
        args = (active, waiting, generation, last_step, before, bounds, frames, step)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        _execute(slots, ops)
        results = tuple(nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in outputs)
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=results[index], src=slots[slot])
        return results

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)])


def run(layout, state, before, bounds, ports, step):
    data = bind(layout, state, before, bounds, ports, step)
    program = build(layout, capacity=state.queue.due.shape[1], nhistory=prod(state.domain.particles.history.shape[2:]),
                    nscalar=state.domain.scalar.shape[2])
    return unpack(state, program.simulate(data))
