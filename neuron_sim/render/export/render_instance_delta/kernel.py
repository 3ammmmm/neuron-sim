"""Stable commits for external render views. History also carries the target key order."""

from collections import namedtuple
from functools import lru_cache
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import (
    execute_compare_ops as _execute, vector_op as _op,
    same_bits as _same, zeros as _zeros)
from neuron_sim.types import Binding

BINDING = Binding('render_instance_delta', ('previous', 'current', 'views'),
                  ('removed', 'added', 'pose', 'resource', 'history', 'counts', 'cameras'))
InstanceRecords = namedtuple('InstanceRecords', 'instance_id generation count camera_id transform resource_id')
RenderInstanceDelta = namedtuple('RenderInstanceDelta', 'removed added pose resource target')


def _words(values):
    return np.ascontiguousarray(values, np.int64).view(np.int32).reshape(*values.shape, 2)


def bind(current, previous, reset=False):
    """Pack valid instance frames without inspecting slot contents or constructing matches."""
    shape = current.count.shape
    matrix = current.transform.shape[-2:]
    capacity = max(1, current.instance_id.shape[2], previous.instance_id.shape[2])
    width = 6 + matrix[0] * 4

    def pack(frame):
        slots = frame.instance_id.shape[2]
        layout = (*shape, slots)
        if (matrix not in ((3, 4), (4, 4)) or frame.transform.shape != (*layout, *matrix)
                or frame.transform.dtype != np.float32 or frame.count.shape != shape or frame.camera_id.shape != shape
                or any(field.shape != layout for field in (frame.instance_id, frame.generation, frame.resource_id))
                or np.any((frame.count < 0) | (frame.count > slots))):
            raise ValueError('expected compatible packed float32 views')
        rows = np.zeros((*shape, capacity, width), np.int32)
        rows[..., :slots, :4] = np.concatenate((_words(frame.instance_id), _words(frame.generation)), axis=-1)
        rows[..., :slots, 4:6] = _words(frame.resource_id)
        rows[..., :slots, 6:] = frame.transform.view(np.int32).reshape(*layout, width - 6)
        return rows.reshape(-1, capacity, width)

    old, new = pack(previous), pack(current)
    reset = np.broadcast_to(np.asarray(reset, bool), shape[:1])
    views = np.empty((*shape, 7), np.int32)
    views[..., 0], views[..., 1], views[..., 2] = previous.count, current.count, reset[:, None]
    views[..., 3:5], views[..., 5:7] = _words(previous.camera_id), _words(current.camera_id)
    inputs = SimpleNamespace(nenv=len(new), previous=old, current=new, views=views.reshape(-1, 1, 7))
    return (capacity, matrix[0]), inputs


def run(current, previous, reset=False, *, launch=None):
    """Return the five logical streams and the next frame, using NKI simulation by default."""
    spec, inputs = bind(current, previous, reset)
    kernel = build(spec)
    if launch is None:
        launch = kernel.simulate_batch
    batches = [launch(*args) for args in kernel.batches(inputs)]
    shape = current.count.shape

    def join(parts):
        tail = parts[0].shape[2:]
        data = np.concatenate(parts).reshape(-1, *tail)[:inputs.nenv]
        return data.reshape(*shape, *tail)

    *tables, counts, cameras = (join(parts) for parts in zip(*batches, strict=True))

    def integer(words, dtype):
        return np.ascontiguousarray(words).view(np.int64)[..., 0].astype(dtype)

    records = []
    for index, table in enumerate(tables):
        source = previous if index == 0 else current
        rows = table[..., :source.instance_id.shape[2], :]
        identity = integer(rows[..., :2], source.instance_id.dtype)
        generation = integer(rows[..., 2:4], source.generation.dtype)
        count = counts[..., 0, index].copy()
        camera = integer(cameras[..., 0, :2] if index == 0 else cameras[..., 0, 2:], source.camera_id.dtype)
        pose = resource = None
        if index in (1, 2, 4):
            pose = rows[..., -4 * spec[1]:].copy().view(np.float32).reshape(current.transform.shape)
        if index in (1, 3, 4):
            resource = integer(rows[..., 4:6], current.resource_id.dtype)
        if index == 4:
            history = current._replace(instance_id=identity, generation=generation, count=count, camera_id=camera,
                                       transform=pose, resource_id=resource)
            pose = resource = None
        records.append(InstanceRecords(identity, generation, count, camera, pose, resource))
    return RenderInstanceDelta(*records), history


def _classify(cx, ordinal, flags):
    old, new, views = (cx.fields[name] for name in BINDING.reads)
    size, width = new.shape
    removed, added, pose, resource, active = (flags.cols(index) for index in range(5))
    ones = cx.temp(size, 1)
    cx.issue('fill', ones, ones, 1)
    for index, mask in enumerate((removed, active)):
        limit = cx.binary('mul_rows', ones, views.cols(index))
        cx.issue('greater', mask, limit, ordinal)
        cx.release(limit)
    cx.release(ones)
    cx.issue('copy', added, active)
    camera = _same(cx, views.cols(3, 2), views.cols(5, 2))
    enabled = cx.temp(1, 1)
    cx.issue('min_cols', enabled, camera)
    keep = cx.binary('lt', views.cols(2), 1)
    cx.issue('mul', enabled, enabled, keep)
    eligible = cx.binary('mul_rows', active, enabled)
    aligned = _zeros(cx, size, width, nl.int32)
    for index in range(size):
        prior = old.rows(index, 1)
        live = removed.rows(index, 1)
        equal = _same(cx, new.cols(0, 4), prior.cols(0, 4))
        match = cx.temp(size, 1)
        cx.issue('min_cols', match, equal)
        cx.issue('mul', match, match, eligible)
        cx.issue('mul_rows', match, match, live)
        _op(cx, 'put', aligned, prior, match)
        cx.issue('sub', added, added, match)
        found = cx.temp(1, 1)
        _op(cx, 'row_sum', found, match)
        cx.issue('sub', live, live, found)
        for tile in (equal, match, found):
            cx.release(tile)
    matched = cx.binary('sub', active, added)
    same = _same(cx, new, aligned)
    for dest, block in ((pose, same.cols(6, width - 6)), (resource, same.cols(4, 2))):
        cx.issue('min_cols', dest, block)
        cx.issue('mul', dest, dest, matched)
        cx.issue('sub', dest, matched, dest)
    for tile in (camera, enabled, keep, eligible, aligned, matched, same):
        cx.release(tile)


def emit(cx):
    """Claim prior rows and scatter five streams at their independent exclusive ranks."""
    old, new, views = (cx.fields[name] for name in BINDING.reads)
    size, width = new.shape
    ordinal = cx.temp(size, 1)
    for index in range(size):
        row = ordinal.rows(index, 1)
        cx.issue('fill', row, row, index)
    flags = cx.temp(size, 5)
    _classify(cx, ordinal, flags)
    ranks = _zeros(cx, 1, 5)
    select = cx.temp(size, 5)
    streams = ((old.cols(0, 4),), (new,), (new.cols(0, 4), new.cols(6, width - 6)), (new.cols(0, 6),), (new,))
    records = []
    for parts in streams:
        table = _zeros(cx, size, sum(part.shape[1] for part in parts), nl.int32)
        ids = table.cols(0, 2)
        cx.issue('fill', ids, ids, -1)
        records.append(table)
    for index in range(size):
        valid = flags.rows(index, 1)
        _op(cx, 'equal', select, ordinal, ranks)
        cx.issue('mul_rows', select, select, valid)
        cx.issue('add', ranks, ranks, valid)
        for channel, parts in enumerate(streams):
            offset = 0
            for part in parts:
                _op(cx, 'put', records[channel].cols(offset, part.shape[1]), part.rows(index, 1), select.cols(channel))
                offset += part.shape[1]
    counts = cx.temp(1, 5, nl.int32)
    cx.issue('copy', counts, ranks)
    cameras = cx.temp(1, 4, nl.int32)
    cx.issue('copy', cameras, views.cols(3, 4))
    for tile in (ordinal, flags, ranks, select):
        cx.release(tile)
    return (*records, counts, cameras)


@lru_cache(maxsize=16)
def build(m, G=1) -> _conv.Kernel:
    size, height = m
    if size < 1 or height not in (3, 4):
        raise ValueError('expected positive physical capacity and affine or homogeneous transforms')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        shape = (1, 7) if name == 'views' else (size, 6 + 4 * height)
        cx.fields[name] = cx.temp(*shape, nl.int32)
    targets = tuple(tile.slot for tile in emit(cx))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(previous, current, views):
        tiles = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, arg in enumerate((previous, current, views)):
            nisa.dma_copy(dst=tiles[num], src=arg)
        _execute(tiles, ops)
        results = tuple(nl.ndarray(shapes[num], nl.int32, buffer=nl.shared_hbm) for num in targets)
        for num, target in enumerate(targets):
            nisa.dma_copy(dst=results[num], src=tiles[target])
        return results

    cx.instructions['DMA'] = len(BINDING.reads) + len(targets)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:3], (np.int32,) * 3)
