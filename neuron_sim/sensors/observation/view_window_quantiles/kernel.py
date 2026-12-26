"""Duration-weighted quantiles and robust latest-reading flags on observation rings."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.sensors.observation.observation_time_align.kernel import _execute, _expand, _history, _keep_minima, _minimum, _words
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('view_window_quantiles',
                  ('ring', 'cursor', 'length', 'timestamps', 'episode', 'current_episode', 'now', 'window',
                   'levels', 'present', 'threshold'),
                  ('quantiles', 'median', 'mad', 'coverage', 'valid', 'outlier'))
WindowData = make_data_class(BINDING.reads + BINDING.writes)


class WindowQuantiles(NamedTuple):
    quantiles: np.ndarray
    median: np.ndarray
    mad: np.ndarray
    coverage: np.ndarray
    valid: np.ndarray
    outlier: np.ndarray


@dataclass(frozen=True)
class Layout:
    capacity: int
    width: int
    queries: int
    _kernels: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def _finite(cx, tile):
    mask = cx.binary('abs', tile)
    cx.issue('lt', mask, mask, float('inf'))
    return mask


def _durations(cx, model):
    """Walk distinct live times backwards; missing readings still split the window."""
    fields = cx.fields
    slot, distance, live = _history(cx, model)
    cx.release(slot)
    times = fields['timestamps']
    end = cx.binary('copy', fields['now'])
    start = cx.binary('sub', end, fields['window'])
    now = _expand(cx, end, *times.shape)
    future = cx.binary('greater', times, now)
    finite = _finite(cx, times)
    cx.issue('lt', future, future, 1.)
    cx.issue('mul', live, live, future)
    cx.issue('mul', live, live, finite)
    _release(cx, now, future, finite)
    reverse = cx.binary('neg', times)
    durations = cx.temp(*times.shape)
    cx.issue('fill', durations, durations, 0.)
    for index in range(model.capacity):
        chosen = cx.binary('copy', live)
        key = _keep_minima(cx, chosen, reverse)
        cx.issue('sub', live, live, chosen)
        age = _keep_minima(cx, chosen, distance)
        if index == 0:
            latest = cx.binary('copy', chosen)
        stamp = cx.binary('neg', key)
        clipped = cx.binary('greater', start, stamp)
        cx.issue('copy_if', stamp, start, clipped)
        span = cx.binary('sub', end, stamp)
        expanded = _expand(cx, span, *times.shape)
        cx.issue('copy_if', durations, expanded, chosen)
        _release(cx, end, chosen, key, age, clipped, span, expanded)
        end = stamp
    _release(cx, end, start, live, distance, reverse)
    return durations, latest


def _lookup(cx, values, weights, times, levels):
    """Stable selection sort by (value, time), retaining each paired prefix weight."""
    width, capacity = values.shape
    remaining = cx.binary('le', weights, 0.)
    cx.issue('lt', remaining, remaining, 1.)
    ordered = cx.temp(width, capacity)
    prefix = cx.temp(width, capacity)
    for index in range(capacity):
        chosen = cx.binary('copy', remaining)
        key = _keep_minima(cx, chosen, values)
        stamp = _keep_minima(cx, chosen, times)
        cx.issue('sub', remaining, remaining, chosen)
        sample = _minimum(cx, chosen, values)
        cx.issue('copy', ordered.cols(index), sample)
        part = cx.binary('mul', chosen, weights)
        column = prefix.cols(index)
        cx.issue('sum_cols', column, part)
        if index:
            cx.issue('add', column, column, prefix.cols(index - 1))
        _release(cx, chosen, key, stamp, sample, part)
    cx.release(remaining)
    total = _expand(cx, prefix.cols(capacity - 1), *levels.shape)
    targets = cx.binary('mul', levels, total)
    endpoint = cx.binary('ge', levels, 1.)
    result = cx.temp(*levels.shape)
    cx.issue('fill', result, result, 0.)
    for index in range(capacity):
        value = _expand(cx, ordered.cols(index), *levels.shape)
        take = cx.binary('lt', value, float('inf'))
        if index:
            previous = _expand(cx, prefix.cols(index - 1), *levels.shape)
            beyond = cx.binary('greater', targets, previous)
            cx.issue('add', beyond, beyond, endpoint)
            cx.issue('mul', take, take, beyond)
            _release(cx, previous, beyond)
        cx.issue('copy_if', result, value, take)
        _release(cx, value, take)
    _release(cx, ordered, prefix, total, targets, endpoint)
    return result


def emit(cx, model, constants=()):
    fields = cx.fields
    values = fields['ring']
    durations, latest = _durations(cx, model)
    usable = _finite(cx, values)
    present = cx.binary('copy', fields['present'])
    cx.issue('mul', usable, usable, present)
    weights = cx.binary('mul_rows', usable, durations)
    current = cx.binary('mul_rows', usable, latest)
    _release(cx, durations, latest, present, usable)
    coverage = fields['coverage']
    cx.issue('sum_cols', coverage, weights)
    empty = cx.binary('le', coverage, 0.)
    valid = cx.binary('lt', empty, 1.)
    cx.issue('copy', fields['valid'], valid)
    times = _expand(cx, fields['timestamps'], *values.shape)
    levels = _expand(cx, fields['levels'], model.width, model.queries + 1)
    selected = _lookup(cx, values, weights, times, levels)
    median = fields['median']
    cx.issue('copy', median, selected.cols(model.queries))
    if model.queries:
        cx.issue('copy', fields['quantiles'], selected.cols(0, model.queries))
    else:
        cx.issue('fill', fields['quantiles'], median, 0.)
    center = _expand(cx, median, *values.shape)
    deviations = cx.binary('sub', values, center)
    cx.issue('abs', deviations, deviations)
    spread = _lookup(cx, deviations, weights, times, levels.cols(model.queries))
    cx.issue('copy', fields['mad'], spread)
    limit = _expand(cx, fields['threshold'], *spread.shape)
    cx.issue('mul', limit, limit, spread)
    recent = cx.select(current, deviations, 0.)
    delta = cx.temp(model.width, 1)
    cx.issue('sum_cols', delta, recent)
    exceeds = cx.binary('greater', delta, limit)
    cx.issue('mul', fields['outlier'], exceeds, valid)
    _release(cx, current, weights, empty, valid, times, levels, selected, center, deviations, spread,
             limit, recent, delta, exceeds)


def build(m, G=1):
    cx = _conv.Context(G)
    history = m.width, m.capacity
    inputs = (history, (1, 1), (1, 1), (1, m.capacity), (4, m.capacity), (4, 1), (1, 1), (1, 1),
              (1, m.queries + 1), history, (1, 1))
    outputs = ((m.width, max(1, m.queries)),) + ((m.width, 1),) * 5
    integers = ('cursor', 'length', 'episode', 'current_episode', 'present', 'valid', 'outlier')
    for name, shape in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    emit(cx, m)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    first = len(inputs)
    count = first + len(outputs)
    cx.instructions['DMA'] = count

    @nki.jit
    def kernel(ring, cursor, length, timestamps, episode, current_episode, now, window, levels, present, threshold):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((ring, cursor, length, timestamps, episode, current_episode, now,
                                        window, levels, present, threshold)):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in range(first, count):
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:first], types)


def prepare(ring, cursor, length, timestamps, episode, current_episode, now, window, levels, *, present=None,
            threshold=3):
    """Pack physical slots without filtering, rotating or sorting the ring."""
    if ring.ndim != 3 or not ring.shape[1] or any(arr.dtype != np.float32 for arr in (ring, timestamps, now, window)):
        raise ValueError('expected float32 ring and times')
    nenv, capacity, width = ring.shape
    for vector, upper in ((cursor, capacity - 1), (length, capacity)):
        if vector.shape != (nenv,) or vector.dtype.kind not in 'iu' or (vector < 0).any() or (vector > upper).any():
            raise ValueError('invalid cursor or length')
    for ids, shape in ((episode, ring.shape[:2]), (current_episode, (nenv,))):
        if ids.shape != shape or ids.dtype.kind not in 'iu':
            raise ValueError('invalid episode IDs')
    if timestamps.shape != ring.shape[:2] or any(arr.shape != (nenv,) or not np.isfinite(arr).all()
                                                for arr in (now, window)) or (window < 0).any():
        raise ValueError('invalid timestamps or window')
    levels = np.asarray(levels, np.float32)
    threshold = np.asarray(threshold, np.float32)
    if levels.ndim != 1 or not ((levels >= 0) & (levels <= 1)).all():
        raise ValueError('expected levels in [0,1]')
    if threshold.ndim or not np.isfinite(threshold) or threshold < 0:
        raise ValueError('invalid threshold')
    if present is None:
        present = np.ones(ring.shape, bool)
    if present.shape == ring.shape[:2]:
        present = np.broadcast_to(present[..., None], ring.shape)
    if present.shape != ring.shape or present.dtype != np.bool_:
        raise ValueError('invalid presence mask')
    model = Layout(capacity, width, levels.size)
    requests = np.concatenate((levels, np.array([0.5], np.float32)))
    data = WindowData(nenv, np.float32, ring.swapaxes(1, 2), cursor, length, timestamps, _words(episode),
                      _words(current_episode[:, None]), now, window, np.broadcast_to(requests, (nenv, requests.size)),
                      present.swapaxes(1, 2), np.broadcast_to(threshold, (nenv,)),
                      np.empty((nenv, width, max(1, levels.size)), np.float32),
                      *(np.empty((nenv, width), dtype) for dtype in (np.float32,) * 3 + (bool,) * 2))
    return model, data


def unpack(model, data):
    return WindowQuantiles(data.quantiles[:, :, :model.queries].swapaxes(1, 2), data.median, data.mad,
                           data.coverage, data.valid, data.outlier)


def view_window_quantiles(*args, **kwargs):
    model, data = prepare(*args, **kwargs)
    if model.width:
        data, _ = _conv.run_segment(model, data, BINDING.segment)
    return unpack(model, data)
