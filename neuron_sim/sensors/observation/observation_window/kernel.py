"""Integrate clipped segments of a physical observation ring on Trainium."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.sensors.observation.observation_time_align.kernel import _execute, _expand
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class ObservationWindowResult(NamedTuple):
    integral: np.ndarray
    square_integral: np.ndarray
    mean: np.ndarray
    rms: np.ndarray
    duration: np.ndarray
    valid: np.ndarray


BINDING = Binding('observation_window', ('ring', 'cursor', 'length', 'timestamps', 'start', 'end', 'present', 'reset'),
                  ObservationWindowResult._fields)
WindowData = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class Layout:
    capacity: int
    channels: int
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def _next(cx, source):
    rows, width = source.shape
    result = cx.temp(rows, width)
    if width > 1:
        cx.issue('copy', result.cols(0, width - 1), source.cols(1, width - 1))
    cx.issue('copy', result.cols(width - 1), source.cols(0))
    return result


def _finite(cx, source):
    mask = cx.binary('abs', source)
    cx.issue('lt', mask, mask, float('inf'))
    return mask


def _edges(cx, capacity):
    """A left slot has a live successor exactly when 0 < age < length."""
    fields = cx.fields
    cursor = cx.binary('copy', fields['cursor'])
    age = cx.temp(1, capacity)
    for slot in range(capacity):
        cx.issue('offset', age.cols(slot), cursor, -1. - slot)
    cx.release(cursor)
    wrap = cx.binary('lt', age, 0.)
    cx.issue('scale', wrap, wrap, float(capacity))
    cx.issue('add', age, age, wrap)
    cx.release(wrap)
    length = _expand(cx, fields['length'], 1, capacity)
    live = cx.binary('greater', length, age)
    cx.issue('ge', age, age, 1.)
    cx.issue('mul', live, live, age)
    _release(cx, age, length)
    reset = _expand(cx, fields['reset'], 1, capacity)
    cx.issue('lt', reset, reset, 1.)
    cx.issue('mul', live, live, reset)
    cx.release(reset)

    finite = _finite(cx, fields['timestamps'])
    first = cx.select(finite, fields['timestamps'], 0.)
    last = _next(cx, first)
    following = _next(cx, finite)
    cx.issue('mul', live, live, finite)
    cx.issue('mul', live, live, following)
    _release(cx, finite, following)
    low = _expand(cx, fields['start'], 1, capacity)
    high = _expand(cx, fields['end'], 1, capacity)
    later = cx.binary('greater', first, low)
    earlier = cx.binary('greater', high, last)
    cx.issue('copy_if', low, first, later)
    cx.issue('copy_if', high, last, earlier)
    _release(cx, later, earlier)
    overlap = cx.binary('greater', high, low)
    cx.issue('mul', live, live, overlap)
    cx.release(overlap)
    width = cx.binary('sub', high, low)
    covered = cx.select(live, width, 0.)
    cx.release(width)
    span = cx.binary('sub', last, first)
    safe = cx.select(live, span, 1.)
    cx.release(span)
    inverse = emit_recip(cx, safe)
    cx.release(safe)
    clipped = cx.binary('greater', last, high)
    cx.release(last)
    fractions = []
    for point in (low, high):
        selected = cx.select(live, point, first)
        cx.release(point)
        cx.issue('sub', selected, selected, first)
        cx.issue('mul', selected, selected, inverse)
        fractions.append(selected)
    _release(cx, first, inverse)
    low, high = fractions
    upper = cx.select(clipped, high, 1.)
    _release(cx, clipped, high)
    return live, covered, low, upper


def _interpolate(cx, before, after, fraction):
    complement = cx.binary('neg', fraction)
    cx.issue('offset', complement, complement, 1.)
    initial = cx.binary('mul_rows', before, complement)
    final = cx.binary('mul_rows', after, fraction)
    cx.issue('add', initial, initial, final)
    _release(cx, complement, final, fraction)
    return initial


def emit(cx, model, constants=()):
    fields = cx.fields
    live, width, low, high = _edges(cx, model.capacity)
    usable = _finite(cx, fields['ring'])
    present = cx.binary('copy', fields['present'])
    cx.issue('mul', usable, usable, present)
    cx.release(present)
    following = _next(cx, usable)
    cx.issue('mul', usable, usable, following)
    cx.issue('mul_rows', usable, usable, live)
    _release(cx, live, following)
    duration = cx.binary('mul_rows', usable, width)
    cx.release(width)
    cx.issue('sum_cols', fields['duration'], duration)
    before = cx.select(usable, fields['ring'], 0.)
    shifted = _next(cx, fields['ring'])
    after = cx.select(usable, shifted, 0.)
    _release(cx, shifted, usable)
    initial = _interpolate(cx, before, after, low)
    final = _interpolate(cx, before, after, high)
    _release(cx, before, after)

    average = cx.binary('add', initial, final)
    cx.issue('scale', average, average, .5)
    cx.issue('mul', average, average, duration)
    cx.issue('sum_cols', fields['integral'], average)
    cx.release(average)
    square = cx.binary('mul', initial, initial)
    cx.issue('mul', initial, initial, final)
    cx.issue('add', square, square, initial)
    cx.issue('mul', final, final, final)
    cx.issue('add', square, square, final)
    cx.issue('scale', square, square, 1. / 3.)
    cx.issue('mul', square, square, duration)
    cx.issue('sum_cols', fields['square_integral'], square)
    _release(cx, initial, final, square, duration)

    zero = cx.binary('fill', fields['duration'], 0.)
    valid = cx.binary('greater', fields['duration'], zero)
    cx.issue('copy', fields['valid'], valid)
    divisor = cx.select(valid, fields['duration'], 1.)
    inverse = emit_recip(cx, divisor)
    cx.issue('mul', fields['mean'], fields['integral'], inverse)
    power = cx.binary('mul', fields['square_integral'], inverse)
    _release(cx, valid, divisor, inverse)
    positive = cx.binary('greater', power, zero)
    finite = cx.binary('lt', power, float('inf'))
    cx.issue('mul', positive, positive, finite)
    cx.release(finite)
    safe = cx.select(positive, power, 1.)
    root = emit_rsqrt(cx, safe)
    cx.issue('mul', fields['rms'], power, root)
    _release(cx, positive, safe, power, root, zero)


def build(m, G=1):
    cx = _conv.Context(G)
    ring_shape = (m.channels, m.capacity)
    inputs = (ring_shape, (1, 1), (1, 1), (1, m.capacity), (1, 1), (1, 1), ring_shape, (1, 1))
    integers = ('cursor', 'length', 'present', 'reset', 'valid')
    names = BINDING.reads + BINDING.writes
    for name, shape in zip(names, inputs + ((m.channels, 1),) * len(BINDING.writes), strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    emit(cx, m)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')
    cx.instructions['DMA'] = len(names)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    first, stop = len(inputs), len(names)

    @nki.jit
    def kernel(ring, cursor, length, timestamps, start, end, present, reset):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((ring, cursor, length, timestamps, start, end, present, reset)):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        outputs = []
        for index in range(first, stop):
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            outputs.append(result)
        return tuple(outputs)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:first], types)


def prepare(ring, cursor, length, timestamps, start, end, *, present=None, reset_ids=()):
    """Pack raw fields only; retain physical slot order and dynamic window bounds."""
    if ring.ndim != 3 or not ring.shape[1] or ring.dtype != np.float32:
        raise ValueError('expected float32 (E,H,C) history with positive capacity')
    nenv, capacity, channels = ring.shape
    for vector, limit in ((cursor, capacity - 1), (length, capacity)):
        if vector.shape != (nenv,) or vector.dtype.kind not in 'iu' or ((vector < 0) | (vector > limit)).any():
            raise ValueError('invalid cursor or length')
    if timestamps.shape != ring.shape[:2] or timestamps.dtype != np.float32:
        raise ValueError('expected float32 timestamps per slot')
    for bound in (start, end):
        if bound.shape != (nenv,) or bound.dtype != np.float32 or not np.isfinite(bound).all():
            raise ValueError('expected finite float32 bounds per environment')
    if present is None:
        present = np.ones(ring.shape, bool)
    if present.dtype != np.bool_ or present.shape not in (ring.shape, timestamps.shape):
        raise ValueError('expected boolean presence per slot or channel')
    if present.ndim == 2:
        present = np.broadcast_to(present[..., None], ring.shape)
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('expected integer reset indices')
    if ((ids < 0) | (ids >= nenv)).any():
        raise IndexError('reset outside batch')
    reset = np.zeros(nenv, bool)
    reset[ids.astype(int)] = True
    outputs = [np.empty((nenv, channels), bool if name == 'valid' else np.float32) for name in BINDING.writes]
    data = WindowData(nenv, np.float32, ring.swapaxes(1, 2), cursor, length, timestamps, start, end,
                      present.swapaxes(1, 2), reset, *outputs)
    return Layout(capacity, channels), data


def observation_window(*args, **kwargs):
    model, data = prepare(*args, **kwargs)
    if model.channels:
        data, _ = _conv.run_segment(model, data, BINDING.segment)
    return ObservationWindowResult(*(getattr(data, name) for name in BINDING.writes))
