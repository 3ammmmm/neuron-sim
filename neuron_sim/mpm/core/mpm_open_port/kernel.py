"""Fixed-capacity MPM ports, with stable device-side allocation and separate face ledgers."""

from contextlib import contextmanager
from math import prod
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, _view, execute_ops
from neuron_sim.types import Binding

BINDING = Binding('mpm_open_port',
                  ('records', 'identity', 'before', 'bounds', 'opened', 'templates', 'orders', 'steps'),
                  ('updated', 'next_identity', 'commit', 'crossings', 'exit_face', 'entry_request',
                   'remaining', 'outgoing', 'incoming', 'active_slot', 'active_count'))


class Flux(NamedTuple):
    mass: np.ndarray
    momentum: np.ndarray
    scalar: np.ndarray


class Result(NamedTuple):
    state: object
    duplicate: np.ndarray
    crossings: np.ndarray
    exit_face: np.ndarray
    entry_request: np.ndarray
    remaining: np.ndarray
    outgoing: Flux
    incoming: Flux
    active_slot: np.ndarray
    active_count: np.ndarray


class _PortContext(Context):
    @contextmanager
    def scratch(self):
        """Release all temporaries allocated inside one static iteration."""
        borrowed = set(range(len(self.shapes))) - self.free
        live = self.live
        yield
        self.free = set(range(len(self.shapes))) - borrowed
        self.live = live

    def full(self, rows, width, value):
        tile = self.temp(rows, width)
        self.issue('fill', tile, tile, value)
        return tile

    def expand(self, tile, rows, width):
        if tile.shape == (rows, width):
            return tile
        result = self.temp(rows, width)
        self.ops.append(('expand', result.ref(), tile.ref(), None))
        self.instructions['Vector'] += 1
        return result

    def sum_rows(self, tile):
        result = self.temp(1, tile.shape[1])
        self.ops.append(('sum_rows', result.ref(), tile.ref(), None))
        self.instructions['Vector'] += 1
        return result

    def equal(self, left, right):
        return self.binary('le', self.binary('abs', self.binary('sub', left, right)), 0.)


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op == 'expand':
            dst, src = _view(slots, dest), _view(slots, left)
            if src.shape[2] != dst.shape[2]:
                src = src.broadcast(2, dst.shape[2])
            if src.shape[3] != dst.shape[3]:
                src = src.broadcast(3, dst.shape[3])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        elif op == 'sum_rows':
            nisa.tensor_reduce(dst=_view(slots, dest).permute((0, 1, 3, 2)),
                               data=_view(slots, left).permute((0, 1, 3, 2)), axis=(3,),
                               op=nl.add, engine=nisa.vector_engine)
        else:
            execute_ops(slots, ((op, dest, left, right),))


def _first_axes(cx, distance, travel):
    """Compare positive travel fractions by cross multiplication, retaining all ties."""
    span = cx.binary('abs', travel)
    scale = cx.select(cx.binary('lt', span, 2.**-48), cx.full(*span.shape, 2.**96), 1.)
    cx.issue('copy_if', scale, cx.full(*span.shape, 2.**-96), cx.binary('ge', span, 2.**48))
    numerator = cx.binary('mul', cx.binary('abs', distance), scale)
    denominator = cx.binary('mul', span, scale)
    later = cx.full(*span.shape, 0.)
    for left, right in ((0, 1), (0, 2), (1, 2)):
        with cx.scratch():
            lhs = cx.binary('mul', numerator.cols(left), denominator.cols(right))
            rhs = cx.binary('mul', numerator.cols(right), denominator.cols(left))
            cx.issue('add', later.cols(left), later.cols(left), cx.binary('greater', lhs, rhs))
            cx.issue('add', later.cols(right), later.cols(right), cx.binary('greater', rhs, lhs))
    return cx.binary('le', later, 0.)


def _exits(cx, records, before, bounds, opened, live):
    size = records.shape[0]
    cross = cx.temp(size, 6)
    face = cx.full(size, 1, -1.)
    with cx.scratch():
        mask = cx.expand(live, size, 3)
        start = cx.select(mask, before, 0.)
        end = cx.select(mask, records.cols(0, 3), 0.)
        lower, upper = (cx.expand(bounds.rows(side, 1), size, 3) for side in range(2))
        outside = cx.binary('add', cx.binary('greater', lower, start), cx.binary('greater', start, upper))
        inside = cx.temp(size, 1)
        cx.issue('sum_cols', inside, outside)
        valid = cx.expand(cx.binary('mul', live, cx.binary('le', inside, 0.)), size, 3)
        low = cx.binary('mul', valid, cx.binary('greater', lower, end))
        high = cx.binary('mul', valid, cx.binary('greater', end, upper))
        moving = cx.binary('add', low, high)
        distance = cx.select(moving, cx.binary('sub', cx.select(low, lower, upper), start), 2.)
        travel = cx.select(moving, cx.binary('sub', end, start), 1.)
        first = _first_axes(cx, distance, travel)
        for number in reversed(range(6)):
            axis = number // 2
            plane = (low, high)[number % 2].cols(axis)
            cx.issue('copy', cross.cols(number), plane)
            hit = cx.binary('mul_rows', plane, opened.cols(number))
            cx.issue('mul', hit, hit, first.cols(axis))
            cx.issue('copy_if', face, cx.full(size, 1, number), hit)
    return cross, face


def _prefix(cx, mask):
    size = mask.shape[0]
    result = cx.binary('copy', mask)
    shift = 1
    while shift < size:
        length = size - shift
        part = cx.binary('add', result.rows(shift, length), result.rows(0, length))
        cx.issue('copy', result.rows(shift, length), part)
        cx.release(part)
        shift *= 2
    return result


def _counter(cx, digits, delta, increment):
    """Little-endian radix 2**16; delta never exceeds SBUF slot capacity."""
    result = cx.temp(*digits.shape)
    for limb in range(4):
        value = cx.binary('add' if increment else 'sub', digits.cols(limb), delta)
        delta = cx.binary('ge', value, 65536.) if increment else cx.binary('lt', value, 0.)
        fix = cx.binary('scale', delta, -65536. if increment else 65536.)
        cx.issue('add', result.cols(limb), value, fix)
    return result


def _claim(cx, free, opened, orders, templates, records, identity, faces):
    size, width = records.shape
    rows = orders.shape[0]
    rank = _prefix(cx, free)
    codes = cx.expand(faces, rows, 6)
    match = cx.equal(cx.expand(orders.cols(3), rows, 6), codes)
    eligible = cx.temp(rows, 1)
    cx.issue('sum_cols', eligible, cx.binary('mul', match, cx.expand(opened, rows, 6)))
    cx.issue('mul', eligible, eligible, orders.cols(0))
    high = cx.temp(rows, 1)
    cx.issue('sum_cols', high, orders.cols(5, 3))
    demand = cx.select(cx.binary('ge', high, 1.), cx.full(rows, 1, size), orders.cols(4))
    cx.issue('mul', demand, demand, eligible)
    updated = cx.select(cx.expand(free, size, width), cx.full(size, width, 0.), records)
    meta = cx.select(cx.expand(free, size, 3), cx.full(size, 3, 0.), identity.cols(0, 3))
    entry = cx.full(size, 1, -1.)
    port = cx.full(size, 1, -1.)
    served = cx.temp(rows, 1)
    for row in range(rows):
        with cx.scratch():
            enough = cx.binary('greater', rank, cx.expand(demand.rows(row, 1), size, 1))
            take = cx.binary('mul', free, cx.binary('le', enough, 0.))
            amount = cx.sum_rows(take)
            cx.issue('copy', served.rows(row, 1), amount)
            cx.issue('sub', rank, rank, cx.expand(amount, size, 1))
            cx.issue('sub', free, free, take)
            cx.issue('copy_if', entry, cx.full(size, 1, row), take)
            cx.issue('copy_if', port, cx.expand(orders.rows(row, 1).cols(3), size, 1), take)
            for dest, source in ((updated, templates), (meta, orders.cols(0, 3))):
                values = cx.expand(source.rows(row, 1), *dest.shape)
                cx.issue('copy_if', dest, values, cx.expand(take, *dest.shape))
    remaining = _counter(cx, orders.cols(4, 4), served, False)
    generation = _counter(cx, identity.cols(3, 4), cx.binary('ge', entry, 0.), True)
    new_id = cx.temp(size, 7)
    cx.issue('copy', new_id.cols(0, 3), meta)
    cx.issue('copy', new_id.cols(3, 4), generation)
    return updated, new_id, entry, port, remaining


def _flux(cx, records, port, channels):
    size = records.shape[0]
    width = 4 + channels
    ledger = cx.temp(6, width)
    with cx.scratch():
        valid = cx.expand(cx.binary('ge', port, 0.), size, width)
        carried = cx.temp(size, width)
        cx.issue('fill', carried.cols(0), carried.cols(0), 1.)
        cx.issue('copy', carried.cols(1, 3 + channels), records.cols(3, 3 + channels))
        clean = cx.select(valid, carried, 0.)
        mass = cx.select(valid, cx.expand(records.cols(6 + channels), size, width), 0.)
        terms = cx.binary('mul', clean, mass)
        for number in range(6):
            with cx.scratch():
                hit = cx.equal(port, cx.full(size, 1, number))
                total = cx.sum_rows(cx.select(cx.expand(hit, size, width), terms, 0.))
                cx.issue('copy', ledger.rows(number, 1), total)
    return ledger


def _active(cx, valid):
    size = valid.shape[0]
    ranks = _prefix(cx, valid)
    active = cx.full(size, 1, -1.)
    indices = _prefix(cx, cx.full(size, 1, 1.))
    for slot in range(size):
        with cx.scratch():
            same = cx.equal(indices, cx.expand(ranks.rows(slot, 1), size, 1))
            hit = cx.binary('mul_rows', same, valid.rows(slot, 1))
            cx.issue('copy_if', active, cx.full(size, 1, slot), hit)
    return active, cx.binary('copy', ranks.rows(size - 1, 1))


def emit(cx, capacity, channels):
    records, identity, before, bounds, opened, templates, orders, steps = (cx.fields[key] for key in BINDING.reads)
    identity, opened, orders, steps = (cx.binary('copy', tile) for tile in (identity, opened, orders, steps))
    commit = cx.temp(1, 5)
    cx.issue('copy', commit.cols(1, 4), steps.rows(1, 1))
    cx.issue('min_cols', commit.cols(0), cx.equal(steps.rows(0, 1), steps.rows(1, 1)))
    fresh = cx.binary('le', commit.cols(0), 0.)
    live = cx.binary('mul_rows', identity.cols(0), fresh)
    cross, exit_face = _exits(cx, records, before, bounds, opened, live)
    keep = cx.binary('mul', identity.cols(0), cx.binary('lt', exit_face, 0.))
    free = cx.binary('mul_rows', cx.binary('le', keep, 0.), fresh)
    if not capacity:
        cx.issue('fill', free, free, 0.)
    faces = cx.temp(1, 6)
    for number in range(6):
        cx.issue('fill', faces.cols(number), faces.cols(number), number)
    updated, meta, entry, port, remaining = _claim(cx, free, opened, orders, templates, records, identity, faces)
    outgoing = _flux(cx, records, exit_face, channels)
    incoming = _flux(cx, updated, port, channels)
    active, count = _active(cx, meta.cols(0))
    outputs = (updated, meta, commit, cross, exit_face, entry, remaining, outgoing, incoming, active, count)
    for key, value in zip(BINDING.writes, outputs, strict=True):
        if key not in ('updated', 'outgoing', 'incoming'):
            integer = cx.temp(*value.shape, nl.int32)
            cx.issue('copy', integer, value)
            value = integer
        cx.fields[key] = value


def build(m=None, G=1, *, nparticle, nrequest, channels, history_shape):
    if m is not None:
        return m.cache((__name__, G, nparticle, nrequest, channels, history_shape),
                       lambda: build(G=G, nparticle=nparticle, nrequest=nrequest,
                                     channels=channels, history_shape=history_shape))
    cx = _PortContext(G)
    size, rows = max(1, nparticle), max(1, nrequest)
    width = 26 + channels + prod(history_shape)
    dims = ((size, width), (size, 7), (size, 3), (2, 3), (1, 6), (rows, width), (rows, 8), (2, 4))
    real, integer = np.float32, np.int32
    types = (real, integer, real, real, integer, real, integer, integer)
    for key, shape, dtype in zip(BINDING.reads, dims, types, strict=True):
        cx.fields[key] = cx.temp(*shape, nl.float32 if dtype == real else nl.int32)
    emit(cx, nparticle, channels)
    indices = tuple(cx.fields[key].slot for key in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(dims) + len(indices)

    @nki.jit
    def kernel(records, identity, before, bounds, opened, templates, orders, steps):
        slots = [nl.ndarray(shape, dtype=dtypes[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        for idx, source in enumerate((records, identity, before, bounds, opened, templates, orders, steps)):
            nisa.dma_copy(dst=slots[idx], src=source)
        _execute(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(dims)], types)


def _digits(value):
    return np.ascontiguousarray(value[..., None]).view(np.uint16).astype(np.int32)


def _decode(parts, dtype=np.int64):
    return np.ascontiguousarray(parts, dtype=np.uint16).view(dtype)[..., 0]


def _check(array, shape, dtype):
    if array.shape != shape:
        raise ValueError(f'expected shape {shape}, got {array.shape}')
    if array.dtype != dtype:
        raise TypeError(f'expected {dtype}, got {array.dtype}')


def _pack(batch, shape, channels, history, extra):
    particles = batch.particles
    tails = ((3,), (3,), (), (), (), (), (3, 3), (3, 3), history)
    for value, tail, kind in zip(particles, tails, (np.float32,) * 4 + (np.int32, bool) + (np.float32,) * 3,
                                 strict=True):
        _check(value, shape + tail, kind)
    _check(batch.scalar, (*shape, channels), np.float32)
    fields = (*particles[:2], batch.scalar, *particles[2:4], *particles[6:])
    real = np.concatenate([field.reshape(*shape, prod(field.shape[2:])) for field in fields], axis=2)
    meta = np.concatenate((particles.particle_valid[..., None], _digits(particles.material), *extra), axis=2)
    return _pad(real), _pad(meta)


def _pad(array):
    if array.shape[1]:
        return array
    return np.zeros((len(array), 1, array.shape[2]), array.dtype)


def run(layout, state, before, bounds, opened, requests, step, *, G=1, launch=None):
    """Settle one open-port frame. launch(kernel, *physical_inputs) defaults to NKI simulation."""
    nenv, size = layout.nenv, layout.nparticle
    if layout.dtype != np.float32:
        raise TypeError('expected float32 layout')
    if requests.count.ndim != 2 or state.scalar.ndim != 3:
        raise ValueError('expected request matrix and scalar channels')
    rows, channels = requests.count.shape[1], state.scalar.shape[2]
    history = state.particles.history.shape[2:]
    _check(before, (nenv, size, 3), np.float32)
    _check(bounds, (nenv, 2, 3), np.float32)
    _check(opened, (nenv, 6), bool)
    _check(state.generation, (nenv, size), np.int64)
    _check(state.last_step, (nenv,), np.int64)
    _check(step, (nenv,), np.int64)
    _check(requests.face, (nenv, rows), np.int32)
    _check(requests.count, (nenv, rows), np.int64)
    if not np.isfinite(bounds).all() or (bounds[:, 0] >= bounds[:, 1]).any():
        raise ValueError('expected finite ordered box bounds')
    if (step < state.last_step).any() or (step < 0).any() or (state.generation < 0).any() or (requests.count < 0).any():
        raise ValueError('stale step or negative counter')
    records, identity = _pack(state, (nenv, size), channels, history, (_digits(state.generation),))
    templates, orders = _pack(requests, (nenv, rows), channels, history,
                              (requests.face[..., None], _digits(requests.count)))
    if not nenv:
        def empty_flux():
            return Flux(*(np.empty((0, 6, *tail), np.float32) for tail in ((), (3,), (channels,))))

        slots = np.empty((0, size), np.intp)
        return Result(state, np.empty(0, bool), np.empty((0, size, 6), bool), slots, slots.copy(),
                      requests.count.copy(), empty_flux(), empty_flux(), slots.copy(), np.empty(0, np.intp))
    data = SimpleNamespace(nenv=nenv, records=records, identity=identity, before=_pad(before), bounds=bounds,
                           opened=opened, templates=templates, orders=orders,
                           steps=_digits(np.stack((state.last_step, step), axis=1)))
    kernel = build(G=G, nparticle=size, nrequest=rows, channels=channels, history_shape=history)
    chunks = []
    for args in kernel.batches(data):
        chunks.append(kernel.simulate_batch(*args) if launch is None else launch(kernel, *args))
    values = (np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:nenv]
              for parts in zip(*chunks, strict=True))
    updated, meta, commit, cross, exit_face, entry, remaining, outgoing, incoming, active, count = values
    updated, meta = updated[:, :size], meta[:, :size]
    generation = _decode(meta[..., 3:])
    if (generation < 0).any():
        raise OverflowError('slot generation exhausted')
    start = 6 + channels
    fields = (updated[..., :3], updated[..., 3:6], updated[..., start], updated[..., start + 1],
              _decode(meta[..., 1:3], np.int32), meta[..., 0].astype(bool),
              updated[..., start+2:start+11].reshape(nenv, size, 3, 3),
              updated[..., start+11:start+20].reshape(nenv, size, 3, 3),
              updated[..., start+20:].reshape(nenv, size, *history))
    next_state = type(state)(type(state.particles)(*fields), updated[..., 6:start], generation,
                             _decode(commit[:, 0, 1:]))

    def ledger(value):
        return Flux(value[..., 0], value[..., 1:4], value[..., 4:])

    def indices(value):
        return value[:, :size, 0].astype(np.intp)

    return Result(next_state, commit[:, 0, 0].astype(bool), cross[:, :size].astype(bool), indices(exit_face),
                  indices(entry), _decode(remaining[:, :rows]), ledger(outgoing), ledger(incoming),
                  indices(active), count[:, 0, 0].astype(np.intp))
