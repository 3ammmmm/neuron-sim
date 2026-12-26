"""Asynchronous scalar observations, reduced over physical slots in SBUF."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.sensors.observation.observation_time_align.kernel import _execute, _expand, _keep_minima, _minimum
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "observation_time_view",
    ("ring", "timestamps", "sample_id", "episode_id", "valid", "cursor", "current_episode", "query_time",
     "linear", "max_age", "fill_value"),
    ("view", "left_id", "right_id", "left_index", "right_index", "age", "usable", "stale"),
)
ViewData = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class Layout:
    capacity: int
    channels: int
    _kernels: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


class ObservationTimeView(NamedTuple):
    view: np.ndarray
    left_id: np.ndarray
    right_id: np.ndarray
    left_index: np.ndarray
    right_index: np.ndarray
    age: np.ndarray
    valid: np.ndarray
    stale: np.ndarray


def _live(cx, model):
    fields = cx.fields
    live = cx.binary("copy", fields["valid"])
    for word in range(4):
        stored = fields["episode_id"].rows(word * model.channels, model.channels)
        current = _expand(cx, fields["current_episode"].rows(word, 1), *live.shape)
        delta = cx.binary("sub", stored, current)
        same = cx.binary("abs", delta)
        cx.issue("lt", same, same, 1.)
        cx.issue("mul", live, live, same)
        _release(cx, current, delta, same)
    for name in ("ring", "timestamps"):
        finite = cx.binary("abs", fields[name])
        cx.issue("lt", finite, finite, float("inf"))
        cx.issue("mul", live, live, finite)
        cx.release(finite)
    return live


def _neighbor(cx, left, query, live, slots, distance):
    """Reduce time first, then cyclic distance; one winner supplies all fields."""
    fields = cx.fields
    stamp = fields["timestamps"]
    channels = stamp.shape[0]
    side = "left" if left else "right"
    mask = cx.binary("greater", stamp, query) if left else cx.binary("greater", query, stamp)
    cx.issue("lt", mask, mask, 1.)
    cx.issue("mul", mask, mask, live)
    score = cx.binary("neg", stamp) if left else stamp
    best = _keep_minima(cx, mask, score)
    if left:
        cx.release(score)
    cx.release(_keep_minima(cx, mask, distance))
    found = cx.binary("lt", best, float("inf"))
    if left:
        cx.issue("neg", best, best)
    def store(source, target, absent):
        winner = _minimum(cx, mask, source)
        result = cx.select(found, winner, absent)
        cx.issue("copy", target, result)
        _release(cx, winner, result)

    store(slots, fields[side + "_index"], -1.)
    for word in range(4):
        source = fields["sample_id"].rows(word * channels, channels)
        store(source, fields[side + "_id"].cols(word), 65535.)
    value = _minimum(cx, mask, fields["ring"])
    sample = cx.select(found, value, 0.)
    _release(cx, mask, value)
    return found, best, sample


def emit(cx, model, constants=()):
    fields = cx.fields
    shape = model.channels, model.capacity
    slots = cx.temp(*shape)
    for index in range(model.capacity):
        cx.issue("fill", slots.cols(index), slots.cols(index), float(index))
    cursor = _expand(cx, fields["cursor"], *shape)
    distance = cx.binary("sub", cursor, slots)
    cx.issue("offset", distance, distance, -1.)
    wrap = cx.binary("lt", distance, 0.)
    cx.issue("scale", wrap, wrap, float(model.capacity))
    cx.issue("add", distance, distance, wrap)
    _release(cx, cursor, wrap)
    live = _live(cx, model)
    query = _expand(cx, fields["query_time"], *shape)
    low, before, start = _neighbor(cx, True, query, live, slots, distance)
    high, after, end = _neighbor(cx, False, query, live, slots, distance)
    _release(cx, query, live, slots, distance)

    clock = _expand(cx, fields["query_time"], model.channels, 1)
    age = fields["age"]
    cx.issue("sub", age, clock, before)
    stale = cx.binary("greater", age, fields["max_age"])
    cx.issue("mul", stale, stale, low)
    cx.issue("copy", fields["stale"], stale)
    missing = cx.binary("greater", fields["linear"], high)
    ready = cx.binary("lt", missing, 1.)
    usable = cx.binary("sub", low, stale)
    cx.issue("mul", usable, usable, ready)
    cx.issue("copy", fields["usable"], usable)
    _release(cx, clock, low, high, stale, missing, ready)

    blend = cx.binary("greater", after, before)
    cx.issue("mul", blend, blend, usable)
    cx.issue("mul", blend, blend, fields["linear"])
    span = cx.binary("sub", after, before)
    denominator = cx.select(blend, span, 1.)
    elapsed = cx.select(blend, age, 0.)
    _release(cx, before, after, span)
    weight = emit_div(cx, elapsed, denominator)
    complement = cx.binary("neg", weight)
    cx.issue("offset", complement, complement, 1.)
    cx.issue("mul", complement, complement, start)
    cx.issue("mul", weight, weight, end)
    cx.issue("add", complement, complement, weight)
    cx.issue("copy_if", start, complement, blend)
    cx.issue("copy", fields["view"], fields["fill_value"])
    cx.issue("copy_if", fields["view"], start, usable)
    _release(cx, start, end, usable, blend, denominator, elapsed, weight, complement)


def build(m, G=1):
    cx = _conv.Context(G)
    history = m.channels, m.capacity
    words = 4 * m.channels, m.capacity
    channel = m.channels, 1
    inputs = (history, history, words, words, history, channel, (4, 1), (1, 1), channel, channel, channel)
    outputs = (channel, (m.channels, 4), (m.channels, 4)) + (channel,) * 5
    for name, shape in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        integer = name in BINDING.writes and name not in ("view", "age")
        cx.fields[name] = cx.temp(*shape, nl.int32 if integer else nl.float32)
    emit(cx, m)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}")
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(inputs) + len(outputs)
    cx.instructions["DMA"] = count

    @nki.jit
    def kernel(ring, timestamps, sample_id, episode_id, valid, cursor, current_episode, query_time,
               linear, max_age, fill_value):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (ring, timestamps, sample_id, episode_id, valid, cursor, current_episode, query_time,
                   linear, max_age, fill_value)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in range(len(sources), count):
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)])


def _words(ids):
    raw = np.ascontiguousarray(ids, dtype=np.int64).view(np.uint16).reshape(*ids.shape, 4)
    return np.moveaxis(raw, -1, 1)


def prepare(ring, time, sample_id, episode_id, valid, cursor, current_episode, query_time, *, linear,
            max_age=np.inf, fill_value=0):
    """Pack only layout and lossless ID words; all selection is runtime work."""
    if ring.ndim != 3 or not ring.shape[1] or ring.dtype != np.float32:
        raise ValueError("expected float32 (E,K,C) ring with positive capacity")
    nenv, capacity, channels = ring.shape
    shape = nenv, channels
    if time.shape != ring.shape or time.dtype != np.float32:
        raise ValueError("expected matching float32 timestamps")
    if query_time.shape != (nenv,) or query_time.dtype != np.float32 or not np.isfinite(query_time).all():
        raise ValueError("expected finite float32 query per environment")
    for ids, expected in ((sample_id, ring.shape), (episode_id, ring.shape), (current_episode, (nenv,))):
        if ids.dtype.kind != "i" or ids.shape != expected:
            raise ValueError("expected signed sample and episode IDs")
    if valid.shape != ring.shape or valid.dtype != bool or (sample_id[valid] < 0).any():
        raise ValueError("invalid live bits or sample IDs")
    if cursor.shape != shape or cursor.dtype.kind not in "iu" or (cursor < 0).any() or (cursor >= capacity).any():
        raise ValueError("invalid cursor")
    linear = np.asarray(linear)
    limit = np.asarray(max_age, np.float32)
    if linear.shape != (channels,) or linear.dtype != bool:
        raise ValueError("expected boolean channel mask")
    if limit.shape not in ((), (channels,)) or not (limit >= 0).all():
        raise ValueError("expected nonnegative scalar or channel limits")
    data = ViewData(
        nenv, np.float32, ring.swapaxes(1, 2), time.swapaxes(1, 2), _words(sample_id.swapaxes(1, 2)),
        _words(episode_id.swapaxes(1, 2)), valid.swapaxes(1, 2), cursor, _words(current_episode), query_time,
        np.broadcast_to(linear, shape), np.broadcast_to(limit, shape), np.broadcast_to(np.float32(fill_value), shape),
        np.empty(shape, np.float32), np.empty((*shape, 4), np.uint16), np.empty((*shape, 4), np.uint16),
        np.empty(shape, np.int64), np.empty(shape, np.int64), np.empty(shape, np.float32),
        np.empty(shape, bool), np.empty(shape, bool),
    )
    return Layout(capacity, channels), data


def unpack(data):
    def ids(words):
        return words.view(np.int64).reshape(data.view.shape)

    return ObservationTimeView(data.view, ids(data.left_id), ids(data.right_id), data.left_index, data.right_index,
                               data.age, data.usable, data.stale)


def observation_time_view(*args, **kwargs):
    model, data = prepare(*args, **kwargs)
    if model.channels and data.nenv:
        data, _ = _conv.run_segment(model, data, BINDING.segment)
    return unpack(data)
