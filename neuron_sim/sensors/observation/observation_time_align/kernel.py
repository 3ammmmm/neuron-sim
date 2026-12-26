"""Runtime bracketing and sampling of asynchronous observation rings."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_acos
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('observation_time_align',
                  ('ring', 'cursor', 'length', 'timestamps', 'episode', 'current_episode', 'query',
                   'present', 'max_age'),
                  ('observation', 'left', 'right', 'age', 'missing', 'valid'))
AlignData = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class Layout:
    capacity: int
    queries: int
    kinds: tuple
    _kernels: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]

    @property
    def width(self):
        return sum(4 if kind == 'rotation' else 1 for kind in self.kinds)


class TimeAlignResult(NamedTuple):
    observation: np.ndarray
    left: np.ndarray
    right: np.ndarray
    age: np.ndarray
    missing: np.ndarray
    valid: np.ndarray


def _expand(cx, source, rows, width):
    result = cx.temp(rows, width)
    cx.ops.append(('expand', result.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1
    return result


def _execute(slots, ops):
    for instruction in ops:
        op, dest, source, _ = instruction
        if op == 'expand':
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, source)
            if dst.shape[2] != src.shape[2]:
                src = src.broadcast(2, dst.shape[2])
            if dst.shape[3] != src.shape[3]:
                src = src.broadcast(3, dst.shape[3])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _history(cx, model):
    fields = cx.fields
    capacity = model.capacity
    slot = cx.temp(1, capacity)
    for index in range(capacity):
        cx.issue('fill', slot.cols(index), slot.cols(index), float(index))
    cursor = _expand(cx, fields['cursor'], 1, capacity)
    distance = cx.binary('sub', cursor, slot)
    cx.release(cursor)
    cx.issue('offset', distance, distance, -1.)
    wrap = cx.binary('lt', distance, 0.)
    cx.issue('scale', wrap, wrap, float(capacity))
    cx.issue('add', distance, distance, wrap)
    cx.release(wrap)
    length = _expand(cx, fields['length'], 1, capacity)
    live = cx.binary('greater', length, distance)
    cx.release(length)
    for word in range(4):
        current = _expand(cx, fields['current_episode'].rows(word, 1), 1, capacity)
        stored = cx.binary('copy', fields['episode'].rows(word, 1))
        diff = cx.binary('sub', current, stored)
        magnitude = cx.binary('abs', diff)
        cx.issue('lt', magnitude, magnitude, 1.)
        cx.issue('mul', live, live, magnitude)
        _release(cx, current, stored, diff, magnitude)
    return slot, distance, live


def _usable(cx, live, channel, times, values):
    usable = cx.binary('copy', cx.fields['present'].rows(channel, 1))
    cx.issue('mul', usable, usable, live)
    for tile in (times, *values):
        finite = cx.binary('abs', tile)
        cx.issue('lt', finite, finite, float('inf'))
        cx.issue('mul', usable, usable, finite)
        cx.release(finite)
    if len(values) == 4:
        magnitude = cx.binary('abs', values[0])
        for value in values[1:]:
            part = cx.binary('abs', value)
            cx.issue('add', magnitude, magnitude, part)
            cx.release(part)
        cx.issue('ge', magnitude, magnitude, 2.**-149)
        cx.issue('mul', usable, usable, magnitude)
        cx.release(magnitude)
    return usable


def _minimum(cx, mask, values):
    candidates = cx.select(mask, values, float('inf'))
    best = cx.temp(mask.shape[0], 1)
    cx.issue('min_cols', best, candidates)
    cx.release(candidates)
    return best


def _keep_minima(cx, eligible, key):
    minimum = _minimum(cx, eligible, key)
    repeated = _expand(cx, minimum, *key.shape)
    worse = cx.binary('greater', key, repeated)
    cx.issue('lt', worse, worse, 1.)
    cx.issue('mul', eligible, eligible, worse)
    _release(cx, repeated, worse)
    return minimum


def _side(cx, left, query, times, usable, distance, slots, values, target):
    """Minimize (signed time, write distance) lexicographically per query."""
    outside = cx.binary('greater', times, query) if left else cx.binary('greater', query, times)
    eligible = cx.binary('lt', outside, 1.)
    cx.release(outside)
    cx.issue('mul', eligible, eligible, usable)
    score = cx.binary('neg' if left else 'copy', times)
    best = _keep_minima(cx, eligible, score)
    cx.release(_keep_minima(cx, eligible, distance))
    cx.release(score)
    found = cx.binary('lt', best, float('inf'))
    if left:
        cx.issue('neg', best, best)
    index = _minimum(cx, eligible, slots)
    physical = cx.select(found, index, -1.)
    cx.issue('copy', target, physical)
    _release(cx, index, physical)
    sample = cx.temp(query.shape[0], len(values))
    for col, value in enumerate(values):
        expanded = _expand(cx, value, *query.shape)
        chosen = _minimum(cx, eligible, expanded)
        cx.issue('fill', sample.cols(col), sample.cols(col), 0.)
        cx.issue('copy_if', sample.cols(col), chosen, found)
        _release(cx, expanded, chosen)
    cx.release(eligible)
    return found, best, sample


def _blend(cx, start, end, fraction):
    complement = cx.binary('neg', fraction)
    cx.issue('offset', complement, complement, 1.)
    rotation = start.shape[1] == 4
    if rotation:
        dot = cx.temp(start.shape[0], 1)
        _math._products(cx, dot, ((start.cols(col), end.cols(col)) for col in range(4)))
        flip = cx.binary('lt', dot, 0.)
        negative = cx.binary('neg', end)
        for col in range(4):
            cx.issue('copy_if', end.cols(col), negative.cols(col), flip)
        magnitude = cx.binary('abs', dot)
        angle = emit_acos(cx, magnitude)
        zero = cx.binary('le', angle, 0.)
        for weight in (complement, fraction):
            argument = cx.binary('mul', weight, angle)
            sine = cx.binary('sin', argument)
            cx.issue('copy_if', sine, weight, zero)
            cx.issue('copy', weight, sine)
            _release(cx, argument, sine)
        _release(cx, dot, flip, negative, magnitude, angle, zero)
    first = _math._scale(cx, complement, start)
    last = _math._scale(cx, fraction, end)
    cx.issue('add', first, first, last)
    _release(cx, last, complement)
    if not rotation:
        return first
    unit = _math._normalize_quat(cx, first)
    cx.release(first)
    return unit


def emit(cx, model, constants=()):
    fields = cx.fields
    shape = model.queries, model.capacity
    slot, offset, live = _history(cx, model)
    slots = _expand(cx, slot, *shape)
    distance = _expand(cx, offset, *shape)
    query = _expand(cx, fields['query'], *shape)
    _release(cx, slot, offset)
    column = 0
    for channel, kind in enumerate(model.kinds):
        width = 4 if kind == 'rotation' else 1
        values = tuple(fields['ring'].rows(column + col, 1) for col in range(width))
        stamp = fields['timestamps'].rows(channel, 1)
        mask = _usable(cx, live, channel, stamp, values)
        usable = _expand(cx, mask, *shape)
        times = _expand(cx, stamp, *shape)
        cx.release(mask)
        low, before, start = _side(cx, True, query, times, usable, distance, slots, values,
                                   fields['left'].cols(channel))
        high, after, end = _side(cx, False, query, times, usable, distance, slots, values,
                                 fields['right'].cols(channel))
        _release(cx, usable, times)
        age = fields['age'].cols(channel)
        cx.issue('sub', age, fields['query'], before)
        if kind != 'discrete':
            cx.issue('mul', low, low, high)
            distinct = cx.binary('greater', after, before)
            cx.issue('mul', distinct, distinct, low)
            span = cx.binary('sub', after, before)
            safe = cx.select(distinct, span, 1.)
            elapsed = cx.select(distinct, age, 0.)
            fraction = emit_div(cx, elapsed, safe)
            blended = _blend(cx, start, end, fraction)
            for col in range(width):
                cx.issue('copy_if', start.cols(col), blended.cols(col), distinct)
            _release(cx, distinct, span, safe, elapsed, fraction, blended)
        output = fields['observation'].cols(column, width)
        cx.issue('fill', output, output, 0.)
        for col in range(width):
            cx.issue('copy_if', output.cols(col), start.cols(col), low)
        limit = _expand(cx, fields['max_age'].cols(channel), model.queries, 1)
        stale = cx.binary('greater', age, limit)
        cx.issue('lt', stale, stale, 1.)
        cx.issue('mul', stale, stale, low)
        cx.issue('copy', fields['valid'].cols(channel), stale)
        cx.issue('lt', fields['missing'].cols(channel), low, 1.)
        _release(cx, low, high, before, after, start, end, limit, stale)
        column += width
    _release(cx, slots, distance, query, live)


def build(m, G=1):
    cx = _conv.Context(G)
    channels = len(m.kinds)
    capacity, queries = m.capacity, m.queries
    inputs = ((m.width, capacity), (1, 1), (1, 1), (channels, capacity), (4, capacity),
              (4, 1), (queries, 1), (channels, capacity), (1, channels))
    outputs = ((queries, m.width),) + ((queries, channels),) * 5
    integers = ('cursor', 'length', 'episode', 'current_episode', 'present', 'left', 'right', 'missing', 'valid')
    for name, shape in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    emit(cx, m)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    first_output = len(inputs)
    field_count = first_output + len(outputs)
    cx.instructions['DMA'] = field_count

    @nki.jit
    def kernel(ring, cursor, length, timestamps, episode, current_episode, query, present, max_age):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((ring, cursor, length, timestamps, episode, current_episode,
                                        query, present, max_age)):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in range(first_output, field_count):
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def _words(ids):
    return np.ascontiguousarray(ids, dtype=np.uint64).view(np.uint16).reshape(*ids.shape, 4).swapaxes(-1, -2)


def prepare(ring, cursor, length, timestamps, episode, current_episode, query, kinds, *, present=None, max_age=np.inf):
    """Pack raw fields only; split integer IDs into exact 16-bit lanes."""
    if ring.ndim != 3 or not ring.shape[1] or query.ndim != 2 or query.shape[0] != len(ring):
        raise ValueError('expected (E,H,W) ring and (E,Q) queries')
    if any(array.dtype != np.float32 for array in (ring, timestamps, query)) or not np.isfinite(query).all():
        raise ValueError('expected float32 inputs and finite queries')
    nenv, capacity, width = ring.shape
    model = Layout(capacity, query.shape[1], tuple(kinds))
    if width != model.width or any(kind not in ('continuous', 'rotation', 'discrete') for kind in kinds):
        raise ValueError('invalid channel layout')
    for vector, upper in ((cursor, capacity - 1), (length, capacity)):
        if vector.shape != (nenv,) or vector.dtype.kind not in 'iu' or (vector < 0).any() or (vector > upper).any():
            raise ValueError('invalid cursor or length')
    if episode.shape != (nenv, capacity) or current_episode.shape != (nenv,):
        raise ValueError('invalid episode shapes')
    if episode.dtype.kind not in 'iu' or current_episode.dtype.kind not in 'iu':
        raise ValueError('expected integer episode IDs')
    shape = (nenv, capacity, len(kinds))
    if timestamps.shape == shape[:2]:
        timestamps = np.broadcast_to(timestamps[..., None], shape)
    if present is None:
        present = np.ones(shape, bool)
    if timestamps.shape != shape or present.shape != shape or present.dtype != np.bool_:
        raise ValueError('invalid channel timestamps or presence')
    limit = np.asarray(max_age, np.float32)
    if limit.shape not in ((), (len(kinds),)) or not (limit >= 0).all():
        raise ValueError('invalid max_age')
    meta = (*query.shape, len(kinds))
    data = AlignData(nenv, np.float32, ring.swapaxes(1, 2), cursor, length, timestamps.swapaxes(1, 2),
                     _words(episode), _words(current_episode[:, None]), query, present.swapaxes(1, 2),
                     np.broadcast_to(limit, (nenv, len(kinds))), np.empty((*query.shape, width), np.float32),
                     np.empty(meta, int), np.empty(meta, int), np.empty(meta, np.float32),
                     np.empty(meta, bool), np.empty(meta, bool))
    return model, data


def observation_time_align(*args, **kwargs):
    """Sample raw float32 history using the simulator, returning logical (E,Q,*) arrays."""
    model, data = prepare(*args, **kwargs)
    if model.queries and model.kinds:
        data, _ = _conv.run_segment(model, data, BINDING.segment)
    return TimeAlignResult(*(getattr(data, name) for name in BINDING.writes))


run = observation_time_align
