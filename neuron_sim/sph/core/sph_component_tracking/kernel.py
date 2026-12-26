"""SPH components and persistent identities on independent environment lanes."""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding

BINDING = Binding('sph_component_tracking', ('state', 'ids', 'valid', 'edges', 'previous', 'cursor', 'ordinal'),
                  ('count', 'region', 'components', 'stats', 'history_ids', 'history_mass', 'owners', 'next_id'))


class ComponentHistory(NamedTuple):
    particle_id: np.ndarray
    mass: np.ndarray
    component_id: np.ndarray
    next_id: np.ndarray


class _Program:
    def __init__(self, cx):
        self.cx = cx
        self.blocks = []

    def fill(self, rows, width, value=0):
        result = self.cx.temp(rows, width)
        self.cx.issue('fill', result, result, float(value))
        return result

    def op(self, name, left, right):
        shape = tuple(max(first, second) for first, second in zip(left.shape, right.shape, strict=True))
        result = self.cx.temp(*shape)
        self.cx.ops.append((name, result.ref(), left.ref(), right.ref()))
        self.cx.instructions['Vector'] += 1
        return result

    def put(self, dst, source, mask):
        self.cx.ops.append(('put', dst.ref(), source.ref(), mask.ref()))
        self.cx.instructions['Vector'] += 1

    def update(self, dst, source, mask):
        keep = self.cx.binary('lt', mask, 0.5)
        retained = self.op('times', dst, keep)
        replacement = self.op('times', source, mask)
        self.cx.issue('add', dst, retained, replacement)

    def reduce(self, value, mode='sum_cols'):
        result = self.cx.temp(value.shape[0], 1)
        self.cx.issue(mode, result, value)
        return result

    def take(self, value, mask):
        return self.reduce(self.op('times', value, mask))

    def first(self, mask, keys):
        for key in keys:
            choices = self.fill(*mask.shape, 65536)
            self.put(choices, key, mask)
            minimum = self.reduce(choices, 'min_cols')
            mask = self.op('times', mask, self.op('eq', key, minimum))
        return mask

    def same(self, left, right):
        matches = self.op('eq', left, right)
        result = matches.rows(0, 1)
        for row in range(1, left.shape[0]):
            result = self.op('times', result, matches.rows(row, 1))
        return result

    @contextmanager
    def loop(self, count):
        self.flush(1)
        before = self.cx.instructions['Vector']
        live = set(range(len(self.cx.shapes))) - self.cx.free
        yield
        self.flush(count)
        self.cx.instructions['Vector'] += (count - 1) * (self.cx.instructions['Vector'] - before)
        for index, shape in enumerate(self.cx.shapes):
            if index not in live and index not in self.cx.free:
                self.cx.release(_conv.Tile(index, 0, shape[2], 0, shape[3]))

    def flush(self, count):
        if self.cx.ops and count:
            self.blocks.append((count, tuple(self.cx.ops)))
        self.cx.ops.clear()


def _words(tile):
    return tuple(tile.rows(row, 1) for row in reversed(range(4)))


def _rank(program, ids, valid, previous):
    cx = program.cx
    width = valid.shape[1]
    rank = program.fill(1, width, width)
    aligned = program.fill(5, width)
    pending = cx.binary('copy', valid)
    index = program.fill(1, 1)
    with program.loop(width):
        winner = program.first(pending, _words(ids))
        program.update(rank, index, winner)
        match = program.same(previous.rows(0, 4), program.take(ids, winner))
        program.update(aligned, program.take(previous.rows(4, 5), match), winner)
        cx.issue('sub', pending, pending, winner)
        cx.issue('offset', index, index, 1.)
    return rank, aligned


def _propagate(program, rank, ordinal, edges, valid):
    cx, op = program.cx, program.op
    width, pairs = rank.shape[1], edges.shape[1]
    labels = cx.binary('copy', rank)
    for transpose in (False, True):
        rows, cols = (width, pairs) if transpose else (pairs, width)
        incidence = program.fill(rows, cols)
        for end in range(2):
            endpoint = edges.rows(end, 1)
            column, row = (ordinal, endpoint) if transpose else (endpoint, ordinal)
            flat = cx.binary('copy', column)
            hit = cx.temp(rows, cols)
            cx.ops.append(('outer_eq', hit.ref(), flat.ref(), row.ref()))
            cx.instructions['Vector'] += 1
            cx.issue('add', incidence, incidence, hit)
            cx.release(flat)
            cx.release(hit)
        if transpose:
            back = op('times', incidence, edges.rows(2, 1))
        else:
            forward = op('times', incidence, valid)
        cx.release(incidence)
    with program.loop(width - 1):
        gathered = program.fill(pairs, width, width)
        program.put(gathered, labels, forward)
        minima = program.reduce(gathered, 'min_cols')
        returned = program.fill(width, pairs, width)
        cx.ops.append(('scatter_min', returned.ref(), minima.ref(), back.ref()))
        cx.instructions['Vector'] += 1
        column = program.reduce(returned, 'min_cols')
        neighbors = cx.temp(1, width)
        cx.ops.append(('flatten', neighbors.ref(), column.ref(), None))
        cx.instructions['Vector'] += 1
        improved = op('minimum', labels, neighbors)
        program.update(labels, improved, valid)
    return labels


def _aggregate(program, rank, labels, aligned, state, ordinal, valid):
    cx, op = program.cx, program.op
    width = rank.shape[1]
    region = program.fill(1, width, -1)
    count = program.fill(1, 1)
    stats = program.fill(8, width)
    score = program.fill(1, width)
    index = program.fill(1, 1)
    clean = program.fill(8, width)
    program.put(clean, state, valid)
    mass = clean.rows(0, 1)
    moments = clean.rows(2, 6)
    cx.issue('copy', moments, op('times', moments, mass))
    overlap = op('minimum', mass, aligned.rows(4, 1))
    old = aligned.rows(0, 4)
    with program.loop(width):
        root = op('eq', labels, index)
        program.update(region, count, root)
        cx.issue('add', count, count, cx.binary('ge', program.reduce(root), 1.))
        selected = op('eq', rank, index)
        target = op('eq', ordinal, program.take(region, selected))
        cx.issue('add', stats, stats, op('times', target, program.take(clean, selected)))
        same_old = program.same(old, program.take(old, selected))
        same_region = op('eq', region, program.take(region, selected))
        contribution = op('times', same_old, program.take(overlap, selected))
        cx.issue('add', score, score, op('times', same_region, contribution))
        cx.issue('offset', index, index, 1.)
    total = stats.rows(0, 1)
    inverse = prim_recip.emit_recip_or(cx, total, cx.binary('greater', total, program.fill(1, width)), 0.)
    center = stats.rows(2, 3)
    cx.issue('copy', center, op('times', center, inverse))
    return region, count, stats, score, mass


def _claim(program, score, old, region, count, ordinal, cursor):
    cx, op = program.cx, program.op
    width = region.shape[1]
    components = program.fill(4, width, 65535)
    owners = program.fill(4, width, 65535)
    zero = program.fill(1, width)
    claimed = program.fill(1, width)
    with program.loop(width):
        best = cx.binary('scale', program.reduce(cx.binary('scale', score, -1.), 'min_cols'), -1.)
        candidates = op('times', op('eq', score, best), cx.binary('greater', score, zero))
        winners = program.first(candidates, (*_words(old), region))
        won = cx.binary('ge', program.reduce(winners), 1.)
        chosen = program.fill(4, width)
        program.put(chosen, old, winners)
        chosen_region = program.fill(1, width)
        program.put(chosen_region, region, winners)
        identity = cx.binary('scale', program.reduce(cx.binary('scale', chosen, -1.), 'min_cols'), -1.)
        slot = cx.binary('scale', program.reduce(cx.binary('scale', chosen_region, -1.), 'min_cols'), -1.)
        target = op('times', op('eq', ordinal, slot), won)
        program.update(components, identity, target)
        cx.issue('add', claimed, claimed, target)
        program.update(score, zero, program.same(old, identity))
        program.update(score, zero, op('eq', region, slot))
    index = program.fill(1, 1)
    next_id = cx.binary('copy', cursor)
    with program.loop(width):
        active = cx.binary('greater', count, index)
        target = op('times', op('eq', ordinal, index), active)
        fresh = cx.binary('sub', target, op('times', target, claimed))
        program.update(components, next_id, fresh)
        program.update(owners, program.take(components, target), op('times', op('eq', region, index), active))
        carry = program.reduce(fresh)
        for row in range(4):
            word = next_id.rows(row, 1)
            cx.issue('add', word, word, carry)
            carry = cx.binary('ge', word, 65536.)
            cx.issue('sub', word, word, cx.binary('scale', carry, 65536.))
        cx.issue('offset', index, index, 1.)
    return components, owners, next_id


def emit(cx):
    program = _Program(cx)
    state, ids, valid, edges, previous, cursor, ordinal = (cx.fields[name] for name in BINDING.reads)
    rank, aligned = _rank(program, ids, valid, previous)
    labels = _propagate(program, rank, ordinal, edges, valid)
    region, count, stats, score, mass = _aggregate(program, rank, labels, aligned, state, ordinal, valid)
    components, owners, next_id = _claim(program, score, aligned.rows(0, 4), region, count, ordinal, cursor)
    history_ids = program.fill(*ids.shape, 65535)
    program.put(history_ids, ids, valid)
    history_mass = cx.binary('copy', mass)
    program.flush(1)
    return tuple(program.blocks), (count, region, components, stats, history_ids, history_mass, owners, next_id)


def _expand(value, dst):
    if value.shape[2] != dst.shape[2]:
        value = value.broadcast(2, dst.shape[2])
    if value.shape[3] != dst.shape[3]:
        value = value.broadcast(3, dst.shape[3])
    return value


def _execute(slots, ops):
    for name, dest, left, right in ops:
        dst = _conv._view(slots, dest)
        if name in ('eq', 'times', 'minimum', 'outer_eq'):
            lhs = _conv._view(slots, left)
            if name == 'outer_eq':
                lhs = slots[left[0]].reshape((128, dst.shape[1], dst.shape[2], 1))
            func = nl.multiply if name == 'times' else (nl.minimum if name == 'minimum' else nl.equal)
            nisa.tensor_tensor(dst=dst, data1=_expand(lhs, dst), data2=_expand(_conv._view(slots, right), dst),
                               op=func, engine=nisa.vector_engine)
        elif name == 'flatten':
            nisa.tensor_copy(dst=dst, src=slots[left[0]].reshape(dst.shape), engine=nisa.vector_engine)
        elif name in ('put', 'scatter_min'):
            source = _conv._view(slots, left)
            if name == 'scatter_min':
                source = slots[left[0]].reshape((128, dst.shape[1], 1, dst.shape[3]))
            mask = _conv._view(slots, right).view(nl.uint32)
            nisa.tensor_copy_predicated(dst=dst, src=_expand(source, dst), predicate=_expand(mask, dst))
        else:
            _conv.execute_ops(slots, ((name, dest, left, right),))


def _loop(slots, count, ops):
    def body(index):
        _execute(slots, ops)
    nl.fori_loop(0, count, body, unroll=False)


def build(nparticle, nslot, G=1, *, nhistory=None):
    nhistory = nparticle if nhistory is None else nhistory
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot, nhistory)):
        raise ValueError('expected positive physical capacities')
    cx = _conv.Context(G)
    sizes = ((8, nparticle), (4, nparticle), (1, nparticle), (3, nslot), (9, nhistory), (4, 1), (1, nparticle))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size)
    blocks, outputs = emit(cx)
    targets = tuple(tile.slot for tile in outputs)
    shapes = tuple(cx.shapes)
    cx.instructions['DMA'] = len(sizes) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(state, ids, valid, edges, previous, cursor, ordinal):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((state, ids, valid, edges, previous, cursor, ordinal)):
            nisa.dma_copy(dst=slots[index], src=source)
        for count, ops in blocks:
            if count == 1:
                _execute(slots, ops)
            else:
                _loop(slots, count, ops)
        results = []
        for slot in targets:
            result = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(sizes)])


def _pack(values):
    words = np.ascontiguousarray(values, dtype='<i8').view('<u2')
    return words.reshape(*values.shape, 4).transpose(0, 2, 1)


def _unpack(words):
    packed = np.ascontiguousarray(words.transpose(0, 2, 1), dtype='<u2')
    return packed.view('<i8')[..., 0]


def _check_ids(ids, valid):
    for row, mask in zip(ids, valid, strict=True):
        enabled = row[mask]
        if (enabled < 0).any() or len(np.unique(enabled)) != len(enabled):
            raise ValueError('expected unique nonnegative particle IDs')


def _previous(history, nenv):
    if history is None:
        return np.full((nenv, 9, 1), 65535, np.float32), np.zeros((nenv, 4, 1), np.float32)
    ids, mass, old, cursor = history
    if (mass.ndim != 2 or len(mass) != nenv or mass.dtype != np.float32 or ids.shape != mass.shape
            or old.shape != mass.shape or cursor.shape != (nenv,) or (cursor < 0).any()
            or any(field.dtype.kind != 'i' for field in (ids, old, cursor))):
        raise ValueError('incompatible history')
    used = ids != -1
    _check_ids(ids, used)
    if ((old[~used] != -1).any() or (old[used] < 0).any() or (old >= cursor[:, None]).any()
            or not np.isfinite(mass[used]).all() or (mass[used] <= 0).any()):
        raise ValueError('invalid history')
    clean = mass.copy()
    clean[~used] = 0
    previous = np.concatenate((_pack(ids), _pack(old), clean[:, None]), axis=1)
    if not mass.shape[1]:
        previous = np.full((nenv, 9, 1), 65535, np.float32)
    return previous, _pack(cursor[:, None])


def run(pos, vel, mass, surface_weight, particle_id, valid, pair, pair_valid, history=None, *, G=1, launch=None):
    """Run a float32 frame; launch may provide compiled execution of the same physical batches."""
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[2] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (E,N,3)')
    nenv, size = pos.shape[:2]
    vel, mass, surface = (np.asarray(field, np.float32) for field in (vel, mass, surface_weight))
    ids, pair = np.asarray(particle_id), np.asarray(pair)
    valid, enabled = np.asarray(valid, bool), np.asarray(pair_valid, bool)
    if (vel.shape != pos.shape or not mass.shape == surface.shape == ids.shape == valid.shape == (nenv, size)
            or enabled.ndim != 2 or len(enabled) != nenv or pair.shape != (*enabled.shape, 2)
            or ids.dtype.kind != 'i' or pair.dtype.kind not in 'iu'):
        raise ValueError('invalid particle or pair layout')
    if not all(np.isfinite(field[valid]).all() for field in (mass, surface, pos, vel)) or (
            (mass[valid] <= 0).any() or (surface[valid] < 0).any()):
        raise ValueError('invalid active particle')
    _check_ids(ids, valid)
    if (pair[enabled] < 0).any() or (pair[enabled] >= size).any():
        raise ValueError('active pair outside particle slots')
    previous, cursor = _previous(history, nenv)
    width, pairs = max(size, 1), max(enabled.shape[1], 1)
    state = np.concatenate((mass[..., None], surface[..., None], pos, vel), axis=2).transpose(0, 2, 1)
    edges = np.concatenate((pair.transpose(0, 2, 1), enabled[:, None]), axis=1)
    data = SimpleNamespace(nenv=nenv, previous=previous, cursor=cursor,
                           ordinal=np.broadcast_to(np.arange(width), (nenv, width)),
                           state=state if size else np.zeros((nenv, 8, 1)),
                           ids=_pack(ids) if size else np.zeros((nenv, 4, 1)),
                           valid=valid if size else np.zeros((nenv, 1)),
                           edges=edges if enabled.shape[1] else np.zeros((nenv, 3, 1)))
    kernel = build(width, pairs, G, nhistory=previous.shape[2])
    shapes = ((1, 1), (1, size), (4, size), (8, size), (4, size), (1, size), (4, size), (4, 1))
    outputs = [np.empty((nenv, *shape), np.float32) for shape in shapes]
    for batch, args in enumerate(kernel.batches(data)):
        results = kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
        start = batch * 128 * G
        for field, result in zip(outputs, results, strict=True):
            chunk = field[start:start + 128 * G]
            chunk[:] = result.reshape(128 * G, *result.shape[2:])[:len(chunk), :, :field.shape[2]]
    count, region, components, stats, history_ids, history_mass, owners, next_id = outputs
    cursor_out = _unpack(next_id)[:, 0]
    if (cursor_out < 0).any():
        raise OverflowError('component ID cursor exhausted')
    history = ComponentHistory(_unpack(history_ids).astype(ids.dtype, copy=False), history_mass[:, 0],
                               _unpack(owners), cursor_out)
    return dict(count=count[:, 0, 0].astype(np.int32), particle_region=region[:, 0].astype(np.int32),
                component_id=_unpack(components), mass=stats[:, 0], surface_weight=stats[:, 1],
                center=stats[:, 2:5].transpose(0, 2, 1), momentum=stats[:, 5:].transpose(0, 2, 1), history=history)
