"""Stable occupied-cell ranks and lexicographic SPH pair compaction."""

from math import ceil, isfinite

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sph_cell_neighbors', ('pos', 'valid'),
                  ('cell', 'particle_id', 'pair', 'pair_valid', 'count', 'overflow', 'distance', 'bad_env'))


def _indices(cx, size):
    indices = cx.temp(size, 1)
    for index in range(size):
        row = indices.rows(index, 1)
        cx.issue('fill', row, row, float(index))
    return indices


def _cells(cx, pos, valid, origin, width):
    enabled = cx.binary('copy', valid)
    exponent = cx.binary('mask_bits', pos, 0x7f800000)
    finite = cx.binary('lt', exponent, float('inf'))
    good = cx.temp(*valid.shape)
    cx.issue('min_cols', good, finite)
    _release(cx, exponent, finite)
    active = cx.binary('mul', enabled, good)
    rejected = cx.binary('sub', enabled, active)
    _release(cx, enabled, good)
    bad = cx.temp(1, 1)
    cx.issue('fill', bad, bad, 0.)
    for index in range(pos.shape[0]):
        cx.issue('add', bad, bad, rejected.rows(index, 1))
    cx.release(rejected)
    clean = cx.binary('fill', pos, 0.)
    scaled = cx.temp(*pos.shape)
    for axis, offset in enumerate(origin):
        cx.issue('copy_if', clean.cols(axis), pos.cols(axis), active)
        cx.issue('offset', scaled.cols(axis), clean.cols(axis), -offset)
    cx.issue('scale', scaled, scaled, 1. / width)
    rounded = cx.temp(*pos.shape, nl.int32)
    cx.issue('copy', rounded, scaled)
    cells = cx.binary('copy', rounded)
    above = cx.binary('greater', cells, scaled)
    cx.issue('sub', cells, cells, above)
    _release(cx, scaled, above)
    for axis in range(3):
        cx.issue('mul', cells.cols(axis), cells.cols(axis), active)
    cx.issue('copy', rounded, cells)
    return clean, active, cells, rounded, bad


def _compare(cx, cells, ones, ids, active, source, reach):
    """Return source-before-target and adjacent-cell masks for all targets."""
    delta = cx.binary('mul_rows', ones, cells.rows(source, 1))
    cx.issue('sub', delta, cells, delta)
    magnitude = cx.binary('abs', delta)
    within = cx.binary('le', magnitude, reach)
    nearby = cx.temp(*active.shape)
    cx.issue('min_cols', nearby, within)
    cx.release(within)
    before = cx.binary('ge', ids, source + 1)
    for axis in (2, 1, 0):
        equal = cx.binary('le', magnitude.cols(axis), 0.)
        positive = cx.binary('ge', delta.cols(axis), 1.)
        cx.issue('mul', before, before, equal)
        cx.issue('add', before, before, positive)
        _release(cx, equal, positive)
    _release(cx, delta, magnitude)
    cx.issue('mul_rows', before, before, active.rows(source, 1))
    cx.issue('mul_rows', nearby, nearby, active.rows(source, 1))
    cx.issue('mul', nearby, nearby, active)
    return before, nearby


def _match(cx, indices, ones, index):
    difference = cx.binary('mul_rows', ones, index)
    cx.issue('sub', difference, difference, indices)
    cx.issue('abs', difference, difference)
    cx.issue('le', difference, difference, 0.)
    return difference


def _bucket_ids(cx, rank, ids, active):
    ordered = cx.temp(*ids.shape, nl.int32)
    cx.issue('fill', ordered, ordered, -1)
    ones = cx.binary('fill', ids, 1.)
    value = cx.temp(*ids.shape, nl.int32)
    for index in range(ids.shape[0]):
        at_rank = _match(cx, ids, ones, rank.rows(index, 1))
        cx.issue('mul_rows', at_rank, at_rank, active.rows(index, 1))
        cx.issue('fill', value, value, index)
        cx.issue('copy_if', ordered, value, at_rank)
        cx.release(at_rank)
    _release(cx, value, ones)
    return ordered


def _distance(cx, squared):
    positive = cx.binary('ge', squared, 2.**-126)
    safe = cx.select(positive, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    length = cx.binary('mul', squared, inverse)
    _release(cx, positive, safe, inverse)
    return length


def emit(cx, pos, valid, origin, width, radius, capacity):
    """Borrow resident inputs. Rank occupied cells and scan the strict upper triangle."""
    size = pos.shape[0]
    clean, active, cells, cell, bad = _cells(cx, pos, valid, origin, width)
    ids = _indices(cx, size)
    rank = cx.binary('fill', ids, 0.)
    ones = cx.binary('fill', pos, 1.)
    total = cx.binary('fill', bad, 0.)
    if capacity:
        slots = _indices(cx, capacity)
        broadcast = cx.binary('fill', slots, 1.)
        pair = cx.temp(capacity, 2, nl.int32)
        cx.issue('fill', pair, pair, -1)
        value = cx.temp(capacity, 1, nl.int32)
        retained = cx.binary('fill', slots, 0.)
    for first in range(size):
        before, near = _compare(cx, cells, ones, ids, active, first, ceil(radius / width))
        cx.issue('add', rank, rank, before)
        cx.release(before)
        if first + 1 < size:
            delta = cx.binary('mul_rows', ones, clean.rows(first, 1))
            cx.issue('sub', delta, clean, delta)
            squared = emit_dot3(cx, delta, delta)
            cx.release(delta)
            inside = cx.binary('lt', squared, radius * radius)
            cx.issue('mul', inside, inside, near)
            for second in range(first + 1, size):
                hit = inside.rows(second, 1)
                if capacity:
                    write = _match(cx, slots, broadcast, total)
                    cx.issue('mul_rows', write, write, hit)
                    for axis, index in enumerate((first, second)):
                        cx.issue('fill', value, value, index)
                        cx.issue('copy_if', pair.cols(axis), value, write)
                    distance2 = cx.binary('mul_rows', broadcast, squared.rows(second, 1))
                    cx.issue('copy_if', retained, distance2, write)
                    _release(cx, write, distance2)
                cx.issue('add', total, total, hit)
            _release(cx, squared, inside)
        cx.release(near)
    _release(cx, clean, cells, ones)
    ordered = _bucket_ids(cx, rank, ids, active)
    _release(cx, rank, ids, active)
    count, overflow, bad_env = (cx.temp(1, 1, nl.int32) for _ in range(3))
    cx.issue('copy', count, total)
    cx.issue('ge', overflow, total, capacity + 1)
    cx.issue('ge', bad_env, bad, 1.)
    _release(cx, total, bad)
    outputs = dict(cell=cell, particle_id=ordered, count=count, overflow=overflow, bad_env=bad_env)
    if capacity:
        _release(cx, slots, broadcast, value)
        flags = cx.temp(capacity, 1, nl.int32)
        cx.issue('ge', flags, pair.cols(0), 0)
        outputs.update(pair=pair, pair_valid=flags, distance=_distance(cx, retained))
        cx.release(retained)
    return outputs


def build(m=None, G=1, *, count=1, origin=(0., 0., 0.), cell_size=1., support_radius=1., capacity=1):
    if type(count) is not int or count < 1 or type(capacity) is not int or capacity < 0:
        raise ValueError('expected positive particle count and nonnegative capacity')
    origin = tuple(float(np.float32(value)) for value in origin)
    width, radius = float(np.float32(cell_size)), float(np.float32(support_radius))
    if len(origin) != 3 or not all(map(isfinite, (*origin, width, radius))) or min(width, radius) <= 0:
        raise ValueError('expected finite xyz origin and positive finite sizes')
    if m is not None:
        key = (__name__, G, count, origin, width, radius, capacity)
        return m.cache(key, lambda: build(G=G, count=count, origin=origin, cell_size=width,
                                         support_radius=radius, capacity=capacity))
    cx = Context(G)
    inputs = cx.temp(count, 3), cx.temp(count, 1, nl.int32)
    fields = emit(cx, *inputs, origin, width, radius, capacity)
    names = tuple(name for name in BINDING.writes if name in fields)
    indices = tuple(fields[name].slot for name in names)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(pos, valid):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=pos)
        nisa.dma_copy(dst=slots[1], src=valid)
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:2], (np.float32, np.int32), output_names=names)
