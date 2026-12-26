"""One-frame contact events. Columns are current points followed by prior events."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.ray_extra.kernel import _Math
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('contact_pair_events', ('records', 'ncon', 'dt'), ('events',))
_Data = make_data_class(BINDING.reads + BINDING.writes)
_PHASE = ('', 'start', 'stay', 'end')
_SHIFTS = (44, 22, 0)
_MASK = (1 << 22) - 1
_PHASE_ROW, _DURATION, _IMPULSE, _TOTAL = range(9, 13)


class PairEvent(NamedTuple):
    generation: int
    geom: tuple[int, int]
    phase: str
    duration: np.float32
    normal_impulse: np.float32
    cumulative_impulse: np.float32


class ContactFrame(NamedTuple):
    generation: tuple[int, ...]
    dtype: np.dtype
    events: tuple[tuple[PairEvent, ...], ...]


@dataclass(frozen=True)
class EventSpec:
    slots: int
    history: int
    _cache: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    @property
    def capacity(self):
        return max(1, self.slots + self.history)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def _encode(target, values):
    """Three exactly representable base-2**22 digits, most significant first."""
    values = np.asarray(values, np.uint64)
    for index, shift in enumerate(_SHIFTS):
        target[:, index] = (values >> shift) & _MASK


def bind(contact_geom, ncon, normal_impulse, generation, dt, previous=None, *, history_slots=None):
    geom, counts, impulses, epochs = map(np.asarray, (contact_geom, ncon, normal_impulse, generation))
    if geom.ndim != 3 or geom.shape[2] != 2 or geom.dtype.kind not in 'iu':
        raise ValueError('expected integer contact_geom (E,S,2)')
    nenv, slots = geom.shape[:2]
    for vector in (epochs, counts):
        if vector.shape != (nenv,) or vector.dtype.kind not in 'iu' or (vector < 0).any():
            raise ValueError('expected nonnegative integer generation and ncon vectors')
    if (counts > slots).any():
        raise ValueError('ncon exceeds contact capacity')
    if impulses.shape != (nenv, slots) or impulses.dtype != np.float32:
        raise ValueError('expected float32 normal_impulse (E,S)')
    step = np.asarray(dt)
    if step.ndim or step.dtype.kind not in 'iuf' or not np.isfinite(np.float32(step)) or np.float32(step) <= 0:
        raise ValueError('expected positive finite dt')
    if previous is not None and (previous.dtype != impulses.dtype or len(previous.events) != nenv):
        raise ValueError('previous batch size or dtype mismatch')
    needed = 0 if previous is None else max(map(len, previous.events), default=0)
    history = needed if history_slots is None else history_slots
    if not isinstance(history, (int, np.integer)) or history < needed:
        raise _conv.CapacityError(f'need {needed} history slots, got {history}')
    spec = EventSpec(slots, int(history))
    if 2 * 13 * 4 * spec.capacity > _conv.CAPACITY:
        raise _conv.CapacityError('contact record and event tiles exceed SBUF capacity')
    records = np.zeros((nenv, 13, spec.capacity), np.float32)
    _encode(records[:, :3, :slots], epochs[:, None])
    for endpoint in range(2):
        start = 3 + endpoint * 3
        _encode(records[:, start:start + 3, :slots], geom[:, :, endpoint])
    records[:, _IMPULSE, :slots] = impulses
    for env, count in enumerate(counts):
        pairs, values = geom[env, :count], impulses[env, :count]
        if (pairs < 0).any() or (pairs[:, 0] == pairs[:, 1]).any():
            raise ValueError('expected distinct nonnegative geometry IDs')
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('expected finite nonnegative impulses')
        if previous is not None:
            if int(epochs[env]) < previous.generation[env]:
                raise ValueError('generation cannot go backwards')
            for column, event in enumerate(previous.events[env], slots):
                record = records[env, :, column]
                for index, value in enumerate((event.generation, *event.geom)):
                    for digit, shift in enumerate(_SHIFTS):
                        record[3 * index + digit] = (int(value) >> shift) & _MASK
                record[9:] = (_PHASE.index(event.phase), *event[3:])
    return spec, _Data(nenv, np.float32, records, counts.astype(np.int32), np.full(nenv, step, np.float32),
                       np.empty_like(records))


def unpack(generation, events):
    rows = []
    for columns in events:
        row = []
        for record in columns.T:
            if record[_PHASE_ROW]:
                epoch, first, second = (sum(int(record[start + digit]) << shift for digit, shift in enumerate(_SHIFTS))
                                        for start in (0, 3, 6))
                row.append(PairEvent(epoch, (first, second), _PHASE[int(record[_PHASE_ROW])], *record[10:]))
        rows.append(tuple(row))
    return ContactFrame(tuple(map(int, generation)), events.dtype, tuple(rows))


class _Ops(_Math):
    def expand(self, source, rows, width):
        tile = self.keep(self.cx.temp(rows, width))
        self.cx.ops.append(('expand', tile.ref(), source.ref(), None))
        self.cx.instructions['Vector'] += 1
        return tile

    def compare(self, left, right):
        """Lexicographic greater and equal, independently in each column."""
        greater = self.op('greater', left, right)
        equal = self.alu('equal', left, right)
        result = greater.rows(0, 1)
        tied = equal.rows(0, 1)
        for digit in range(1, left.shape[0]):
            result = self.op('add', result, self.all(tied, greater.rows(digit, 1)))
            tied = self.all(tied, equal.rows(digit, 1))
        return result, tied


def _execute(tiles, ops):
    for instruction in ops:
        name, dest, left, right = instruction
        if name == 'expand':
            dst, src = _conv._view(tiles, dest), _conv._view(tiles, left)
            if src.shape[2] != dst.shape[2]:
                src = src.broadcast(2, dst.shape[2])
            if src.shape[3] != dst.shape[3]:
                src = src.broadcast(3, dst.shape[3])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        elif name == 'equal':
            nisa.tensor_tensor(dst=_conv._view(tiles, dest), data1=_conv._view(tiles, left),
                               data2=_conv._view(tiles, right), op=nl.equal, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(tiles, (instruction,))


def emit(cx, model):
    work = _Ops(cx)
    width = model.capacity
    records, events = cx.fields['records'], cx.fields['events']
    index = work.keep(cx.temp(1, width))
    for column in range(width):
        cx.issue('fill', index.cols(column), index.cols(column), float(column))
    current = work.op('greater', work.expand(cx.fields['ncon'], 1, width), index)
    phase = records.rows(_PHASE_ROW, 1)
    old = work.all(work.op('ge', phase, 1.), work.op('le', phase, 2.))
    first, second = records.rows(3, 3), records.rows(6, 3)
    reverse, _ = work.compare(first, second)
    swap = work.expand(reverse, 3, width)
    candidates = work.op('copy', records)
    cx.issue('copy_if', candidates.rows(3, 3), second, swap)
    cx.issue('copy_if', candidates.rows(6, 3), first, swap)
    keys = candidates.rows(0, 9)
    keep = work.op('add', current, old)
    impulse = candidates.rows(_IMPULSE, 1)
    cx.issue('fill', impulse, impulse, 0.)
    stay = work.const(index, 0)
    duration, cumulative = candidates.rows(_DURATION, 1), candidates.rows(_TOTAL, 1)
    for column in range(model.slots + model.history):
        step = _Ops(cx)
        same = step.alu('equal', keys, step.expand(keys.cols(column), 9, width))
        match = same.rows(0, 1)
        for digit in range(1, 9):
            match = step.all(match, same.rows(digit, 1))
        if column < model.slots:
            hit = step.all(match, step.expand(current.cols(column), 1, width))
            later = step.op('ge', index, float(column + 1))
            cx.issue('copy_if', keep, step.const(index, 0), step.all(hit, later))
            value = step.expand(records.rows(_IMPULSE, 1).cols(column), 1, width)
            cx.issue('add', impulse, impulse, step.select(hit, value, 0.))
        else:
            claim = step.all(match, current, step.expand(old.cols(column), 1, width))
            cx.issue('add', stay, stay, claim)
            for target, source_row in ((duration, _DURATION), (cumulative, _TOTAL)):
                cx.issue('copy_if', target, step.expand(records.rows(source_row, 1).cols(column), 1, width), claim)
        step.finish()
    cx.issue('add', duration, duration, work.all(current, work.expand(cx.fields['dt'], 1, width)))
    cx.issue('add', cumulative, cumulative, impulse)
    cx.issue('add', candidates.rows(_PHASE_ROW, 1), work.op('add', current, stay), work.op('scale', old, 3.))
    cx.issue('fill', events, events, 0.)
    for column in range(width):
        step = _Ops(cx)
        before, _ = step.compare(step.expand(keys.cols(column), 9, width), keys)
        rank = step.keep(cx.temp(1, 1))
        cx.issue('sum_cols', rank, step.all(before, keep))
        destination = step.alu('equal', index, step.expand(rank, 1, width))
        write = step.all(destination, step.expand(keep.cols(column), 1, width))
        cx.issue('copy_if', events, step.expand(candidates.cols(column), 13, width), step.expand(write, 13, width))
        step.finish()
    work.finish()


def build(m: EventSpec, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    for name in BINDING.reads + BINDING.writes:
        rows, width = (13, model.capacity) if name in ('records', 'events') else (1, 1)
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name == 'ncon' else nl.float32)
    cx.instructions['DMA'] = 4
    emit(cx, model)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(records, ncon, dt):
        tiles = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=tiles[0], src=records)
        nisa.dma_copy(dst=tiles[1], src=ncon)
        nisa.dma_copy(dst=tiles[2], src=dt)
        _execute(tiles, ops)
        result = nl.ndarray(shapes[3], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=tiles[3])
        return result

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:3], (np.float32, np.int32, np.float32))


def contact_pair_events(contact_geom, ncon, normal_impulse, generation, dt, previous=None):
    spec, data = bind(contact_geom, ncon, normal_impulse, generation, dt, previous)
    return unpack(generation, build(spec).simulate(data).events)
