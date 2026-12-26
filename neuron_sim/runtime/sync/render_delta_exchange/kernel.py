"""Lossless device exchange of fixed-layout, external-slot-ordered snapshots.

Counts and indices have independent streams: remove, move, add, then one
stream per field for dirty destinations, starts and exclusive stops, in
that order. Only removals index the old frame. Records pack three ID streams,
each field's dense payload and finally move sources. Unused rows are zero.
"""

from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('render_delta_exchange', ('previous', 'current', 'reset'),
                  ('counts', 'indices', 'records', 'dirty', 'history'))


@dataclass(frozen=True)
class ExchangeSpec:
    """Rows start with a signed ID (low word first), then opaque 32-bit field words."""

    slots: int
    widths: tuple[int, ...]
    id_words: int = 1


# Short local names for the comparison helpers in runtime.conv.
_op = _conv.vector_op
_execute = _conv.execute_compare_ops
_zeros = _conv.zeros
_same = _conv.same_bits


def _match(cx, spec, ordinal, flags):
    old, new, reset = (cx.fields[name] for name in BINDING.reads)
    size, words = new.shape
    ids = spec.id_words
    removed, moved, added = (flags.cols(index) for index in range(3))
    active = cx.binary('ge', new.cols(ids - 1), 0)
    cx.issue('ge', removed, old.cols(ids - 1), 0)
    cx.issue('copy', added, active)
    enabled = cx.binary('lt', reset, 1)
    eligible = cx.binary('mul_rows', active, enabled)
    aligned = _zeros(cx, size, words, nl.int32)
    sources = _zeros(cx, size, 1)
    for index in range(size):
        prior = old.rows(index, 1)
        equal = _same(cx, new.cols(0, ids), prior.cols(0, ids))
        match = cx.temp(size, 1)
        cx.issue('min_cols', match, equal)
        cx.issue('mul', match, match, eligible)
        _op(cx, 'put', aligned, prior, match)
        _op(cx, 'put', sources, ordinal.rows(index, 1), match)
        cx.issue('sub', added, added, match)
        found = cx.temp(1, 1)
        _op(cx, 'row_sum', found, match)
        source = removed.rows(index, 1)
        cx.issue('sub', source, source, found)
        for tile in (found, match, equal):
            cx.release(tile)
    matched = cx.binary('sub', active, added)
    stationary = cx.temp(size, 1)
    _op(cx, 'equal', stationary, sources, ordinal)
    cx.issue('mul', stationary, stationary, matched)
    cx.issue('sub', moved, matched, stationary)
    same = _same(cx, new, aligned)
    offset = ids
    for field, width in enumerate(spec.widths):
        unchanged = cx.temp(size, 1)
        cx.issue('min_cols', unchanged, same.cols(offset, width))
        cx.issue('mul', unchanged, unchanged, matched)
        cx.issue('sub', flags.cols(3 + field), active, unchanged)
        cx.release(unchanged)
        offset += width
    for tile in (active, enabled, eligible, aligned, matched, stationary, same):
        cx.release(tile)
    return sources


def _edges(cx, flags, fields):
    size = flags.shape[0]
    dirty, starts, ends = (flags.cols(3 + block * fields, fields) for block in range(3))
    cx.issue('copy', starts, dirty)
    cx.issue('copy', ends, dirty)
    if size > 1:
        left, right = dirty.rows(0, size - 1), dirty.rows(1, size - 1)
        cx.issue('greater', starts.rows(1, size - 1), right, left)
        cx.issue('greater', ends.rows(0, size - 1), left, right)
    return dirty


def emit(cx, spec):
    """Compact remove/move/add, dirty slots, run starts and exclusive stops in parallel."""
    size, fields, ids = spec.slots, len(spec.widths), spec.id_words
    old, new = cx.fields['previous'], cx.fields['current']
    channels = 3 + 3 * fields
    ordinal = cx.temp(size, 1)
    for index in range(size):
        row = ordinal.rows(index, 1)
        cx.issue('fill', row, row, index)
    flags = cx.temp(size, channels)
    sources = _match(cx, spec, ordinal, flags)
    dirty = _edges(cx, flags, fields)
    counts = _zeros(cx, 1, channels)
    indices = _zeros(cx, size, channels)
    records = _zeros(cx, size, 3 * ids + 1 + sum(spec.widths), nl.int32)
    source_slots = cx.temp(size, 1, nl.int32)
    cx.issue('copy', source_slots, sources)
    streams = [old.cols(0, ids), new.cols(0, ids), new.cols(0, ids)]
    offset = ids
    for width in spec.widths:
        streams.append(new.cols(offset, width))
        offset += width
    select = cx.temp(size, channels)
    for index in range(size):
        valid = flags.rows(index, 1)
        _op(cx, 'equal', select, ordinal, counts)
        cx.issue('mul_rows', select, select, valid)
        cx.issue('add', counts, counts, valid)
        _op(cx, 'put', indices, ordinal.rows(index, 1), select)
        stops = indices.cols(channels - fields, fields)
        cx.issue('add', stops, stops, select.cols(channels - fields, fields))
        offset = 0
        for channel, stream in enumerate(streams):
            width = stream.shape[1]
            _op(cx, 'put', records.cols(offset, width), stream.rows(index, 1), select.cols(channel))
            offset += width
        _op(cx, 'put', records.cols(offset), source_slots.rows(index, 1), select.cols(1))
    outputs = {}
    for name, tile in (('counts', counts), ('indices', indices), ('dirty', dirty)):
        outputs[name] = cx.temp(*tile.shape, nl.int32)
        cx.issue('copy', outputs[name], tile)
    outputs.update(records=records, history=new)
    for tile in (ordinal, flags, sources, counts, indices, source_slots, select):
        cx.release(tile)
    return outputs


def build(m: ExchangeSpec, G=1) -> _conv.Kernel:
    """Build for a static external layout; only snapshots and reset bits are dynamic."""
    if m.slots < 1 or not m.widths or min(m.widths) < 1 or m.id_words not in (1, 2):
        raise ValueError('expected positive capacity and field widths, and 32- or 64-bit IDs')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        shape = (1, 1) if name == 'reset' else (m.slots, m.id_words + sum(m.widths))
        cx.fields[name] = cx.temp(*shape, nl.int32)
    outputs = emit(cx, m)
    targets = tuple(outputs[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(previous, current, reset):
        tiles = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, arg in enumerate((previous, current, reset)):
            nisa.dma_copy(dst=tiles[num], src=arg)
        _execute(tiles, ops)
        results = tuple(nl.ndarray(shapes[num], nl.int32, buffer=nl.shared_hbm) for num in targets)
        for num, target in enumerate(targets):
            nisa.dma_copy(dst=results[num], src=tiles[target])
        return results

    cx.instructions['DMA'] = 3 + len(targets)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:3], (np.int32,) * 3)
