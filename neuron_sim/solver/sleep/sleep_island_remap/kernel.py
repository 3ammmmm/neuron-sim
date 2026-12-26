"""Current-frame sleep components with persistent body columns, not persistent roots."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding


class SleepRemap(NamedTuple):
    nisland: np.ndarray
    body_island: np.ndarray
    members: np.ndarray
    quiet_time: np.ndarray
    island_time: np.ndarray
    asleep: np.ndarray
    wake: np.ndarray


BINDING = Binding('sleep_island_remap', ('body_island', 'quiet_time', 'asleep', 'edges', 'valid', 'wake'),
                  SleepRemap._fields)


def _issue(cx, op, dst, left, right=None):
    cx.ops.append((op, dst.ref(), left.ref(), None if right is None else right.ref()))
    cx.instructions['GpSimd' if op == 'indices' else 'Vector'] += 1
    return dst


def _expand(tile, dst):
    if tile.shape[2] != dst.shape[2]:
        tile = tile.broadcast(2, dst.shape[2])
    if tile.shape[3] != dst.shape[3]:
        tile = tile.broadcast(3, dst.shape[3])
    return tile


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op not in ('indices', 'transpose', 'eq', 'ne', 'gt', 'product', 'minimum', 'maximum', 'overwrite'):
            _conv.execute_ops(slots, (instruction,))
            continue
        dst = _conv._view(slots, dest)
        source = _conv._view(slots, left)
        if op == 'indices':
            nisa.iota(dst=dst, pattern=[[0, dst.shape[1]], [0, 1], [1, dst.shape[3]]])
        elif op == 'transpose':
            nisa.tensor_copy(dst=dst, src=source.permute((0, 1, 3, 2)), engine=nisa.vector_engine)
        else:
            lhs = _expand(source, dst)
            rhs = _expand(_conv._view(slots, right), dst)
            if op == 'overwrite':
                nisa.tensor_copy_predicated(dst=dst, src=lhs, predicate=rhs.view(nl.uint32))
            else:
                func = {'eq': nl.equal, 'ne': nl.not_equal, 'gt': nl.greater, 'product': nl.multiply,
                        'minimum': nl.minimum, 'maximum': nl.maximum}[op]
                nisa.tensor_tensor(dst=dst, data1=lhs, data2=rhs, op=func, engine=nisa.vector_engine)


def _components(cx, ids, edges, valid):
    """Each edge replaces every occurrence of the larger root, including prior merges."""
    width = ids.shape[1]
    roots = cx.binary('copy', ids)
    hits = cx.temp(2, width)
    pair = cx.temp(2, 1)
    smaller, larger = cx.temp(1, 1), cx.temp(1, 1)
    for slot in range(edges.shape[0]):
        _issue(cx, 'transpose', pair, edges.rows(slot, 1))
        _issue(cx, 'eq', hits, pair, ids)
        _issue(cx, 'product', hits, hits, roots)
        cx.issue('sum_cols', pair, hits)
        _issue(cx, 'minimum', smaller, pair.rows(0, 1), pair.rows(1, 1))
        _issue(cx, 'maximum', larger, pair.rows(0, 1), pair.rows(1, 1))
        replace = hits.rows(0, 1)
        _issue(cx, 'eq', replace, roots, larger)
        _issue(cx, 'product', replace, replace, valid.cols(slot))
        _issue(cx, 'overwrite', roots, smaller, replace)
    for tile in (hits, pair, smaller, larger):
        cx.release(tile)
    first = _issue(cx, 'eq', cx.temp(1, width), roots, ids)
    count = cx.temp(1, 1)
    cx.issue('sum_cols', count, first)
    column = _issue(cx, 'transpose', cx.temp(width, 1), roots)
    rank = _issue(cx, 'gt', cx.temp(width, width), column, ids)
    _issue(cx, 'product', rank, rank, first)
    cx.issue('sum_cols', column, rank)
    labels = _issue(cx, 'transpose', roots, column)
    _issue(cx, 'transpose', column, ids)
    members = _issue(cx, 'eq', rank, column, labels)
    cx.release(column)
    cx.release(first)
    return count, labels, members


def emit(cx, quiet_time, asleep, edges, valid, wake):
    width = quiet_time.shape[1]
    ids = cx.temp(1, width)
    _issue(cx, 'indices', ids, ids)
    count, labels, members = _components(cx, ids, edges, valid)
    scratch = cx.temp(width, width)

    def total(values):
        column = cx.temp(width, 1)
        _issue(cx, 'product', scratch, members, values)
        cx.issue('sum_cols', column, scratch)
        return column

    size = cx.temp(width, 1)
    cx.issue('sum_cols', size, members)
    sleepers, sources = total(asleep), total(wake)
    mixed = cx.binary('greater', size, sleepers)
    cx.issue('mul', mixed, mixed, sleepers)
    cx.issue('add', sources, sources, mixed)
    cx.issue('ge', sources, sources, 1.)
    _issue(cx, 'transpose', scratch, members)
    reset = _issue(cx, 'transpose', ids, sources)
    _issue(cx, 'product', scratch, scratch, reset)
    cx.issue('sum_cols', sources, scratch)
    propagated = _issue(cx, 'transpose', ids, sources)
    retained = cx.binary('lt', propagated, 1.)
    history = cx.select(retained, quiet_time, 0.)
    sleeping = cx.binary('mul', retained, asleep)
    cx.issue('fill', scratch, scratch, float('inf'))
    _issue(cx, 'overwrite', scratch, history, members)
    cx.issue('min_cols', sources, scratch)
    timers = cx.select(size, sources, 0.)
    _issue(cx, 'ne', retained, history, history)
    nan_count = total(retained)
    cx.issue('fill', sources, sources, float('nan'))
    cx.issue('copy_if', timers, sources, nan_count)
    island_time = _issue(cx, 'transpose', cx.temp(1, width), timers)
    for tile in (scratch, size, sleepers, sources, mixed, retained, timers, nan_count):
        cx.release(tile)
    outputs = []
    for field in (count, labels, members, history, island_time, sleeping, propagated):
        if field not in (history, island_time):
            integer = cx.temp(*field.shape, nl.int32)
            cx.issue('copy', integer, field)
            cx.release(field)
            field = integer
        outputs.append(field)
    return outputs


def build(m=None, G=1, *, nbody=None, nedge=None):
    if m is not None:
        return m.cache((__name__, G, nbody, nedge), lambda: build(
            G=G, nbody=m.nbody if nbody is None else nbody, nedge=m.nedge if nedge is None else nedge))
    if not nbody or nbody < 0 or nedge is None or nedge < 0:
        raise ValueError('expected positive nbody and nonnegative nedge')
    cx = _conv.Context(G)
    slots = max(1, nedge)
    inputs = (cx.temp(1, nbody), cx.temp(1, nbody, nl.int32), cx.temp(slots, 2, nl.int32),
              cx.temp(1, slots, nl.int32), cx.temp(1, nbody, nl.int32))
    values = [inputs[0], *(cx.binary('copy', tile) for tile in inputs[1:])]
    targets = tuple(tile.slot for tile in emit(cx, *values))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(targets)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(quiet_time, asleep, edges, valid, wake):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((quiet_time, asleep, edges, valid, wake)):
            nisa.dma_copy(dst=tiles[index], src=source)
        execute_ops(tiles, ops)
        result = []
        for index in targets:
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[index])
            result.append(output)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:5], (np.float32,) + (np.int32,) * 4, BINDING.reads[1:], BINDING.writes)


def bind(body_island, quiet_time, asleep, edges, valid, wake):
    if body_island.ndim != 2 or body_island.dtype.kind != 'i':
        raise ValueError('expected signed integer (nenv, nbody) labels')
    nenv, nbody = body_island.shape
    if any(field.shape != body_island.shape for field in (quiet_time, asleep, wake)):
        raise ValueError('inconsistent body shapes')
    if quiet_time.dtype != np.float32:
        raise TypeError('expected float32 timers')
    if valid.ndim != 2 or valid.shape[0] != nenv or edges.shape != (*valid.shape, 2):
        raise ValueError('expected edge pairs and matching validity mask')
    if any(mask.dtype != np.bool_ for mask in (asleep, valid, wake)) or edges.dtype.kind not in 'iu':
        raise ValueError('expected boolean masks and integer endpoints')
    active = edges[valid]
    if (active < 0).any() or (active >= nbody).any():
        raise ValueError('enabled edge endpoint out of range')
    if not valid.shape[1]:
        edges, valid = np.zeros((nenv, 1, 2), np.int32), np.zeros((nenv, 1), bool)
    return SimpleNamespace(nenv=nenv, quiet_time=quiet_time, asleep=asleep, edges=edges, valid=valid, wake=wake)


def run(body_island, quiet_time, asleep, edges, valid, wake, *, G=1):
    data = bind(body_island, quiet_time, asleep, edges, valid, wake)
    nenv, nbody = body_island.shape
    result = SleepRemap(np.zeros(nenv, np.int32), np.empty(body_island.shape, np.int32),
                        np.empty((nenv, nbody, nbody), bool), np.empty_like(quiet_time), np.empty_like(quiet_time),
                        np.empty_like(asleep), np.empty_like(wake))
    if nbody and nenv:
        program = build(G=G, nbody=nbody, nedge=valid.shape[1])
        batch = 128 * G
        for index, args in enumerate(program.batches(data)):
            for field, raw in zip(result, program.simulate_batch(*args), strict=True):
                chunk = field[index * batch:(index + 1) * batch]
                chunk[:] = raw.reshape(batch, *field.shape[1:])[:len(chunk)]
    return result
