"""Commit one frame of contact counts, without reading or moving contact records.

pair_count is a nonnegative int32 total per pair in ContactLayout order (not
running block prefixes). Pair-local rejections never enter compact's input.
Only losses from the shared condim budgets update the sticky diagnostics.
"""

from collections import Counter, defaultdict
from itertools import groupby

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import flags, layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('resident_contact_overflow', ('flags', 'overflow_count', 'pair_count'),
                  ('ncon', 'pair_dropped', 'contact_overflow', 'truncated', 'flags', 'overflow_count'))
_BLOCK = 256
_MJ_MAXCONPAIR = 50


def _groups(contact):
    limits = [None] * contact.npair
    for entries in contact.candidates.values():
        for pair, _, width in entries:
            family = contact.families[contact.pair_family[pair]].name
            if family in ('hfield_sphere', 'hfield_capsule', 'hfield_convex'):
                width = min(width, _MJ_MAXCONPAIR)
            limits[pair] = (int(contact.pair_dim[pair]), width)
    capacities = Counter(map(int, contact.contact_dim))
    groups = defaultdict(list)
    start = 0
    for (dim, limit), run in groupby(limits):
        stop = start + sum(1 for _ in run)
        for first in range(start, stop, _BLOCK):
            groups[dim].append((first, min(first + _BLOCK, stop), limit))
        start = stop
    return tuple((capacities[dim], tuple(blocks)) for dim, blocks in groups.items())


def _add(dst, left, right):
    nisa.tensor_tensor(dst=dst, data1=left, data2=right, op=nl.add, engine=nisa.gpsimd_engine)


def emit_block(raw, limit, clipped, subtotal, rejected, partial):
    """Accumulate one disjoint run into SBUF, keeping pair loss separate."""
    nisa.memset(dst=clipped, value=limit)
    nisa.tensor_tensor(dst=clipped, data1=raw, data2=clipped, op=nl.minimum, engine=nisa.gpsimd_engine)
    nisa.tensor_reduce(dst=partial, data=clipped, op=nl.add, axis=(3,), engine=nisa.gpsimd_engine)
    _add(subtotal, subtotal, partial)
    nisa.tensor_tensor(dst=clipped, data1=raw, data2=clipped, op=nl.subtract, engine=nisa.gpsimd_engine)
    nisa.tensor_reduce(dst=partial, data=clipped, op=nl.add, axis=(3,), engine=nisa.gpsimd_engine)
    _add(rejected, rejected, partial)


def emit_group(subtotal, capacity, kept, ncon, dropped):
    """Apply a shared capacity once, after all families in this condim."""
    nisa.memset(dst=kept, value=capacity)
    nisa.tensor_tensor(dst=kept, data1=subtotal, data2=kept, op=nl.minimum, engine=nisa.gpsimd_engine)
    _add(ncon, ncon, kept)
    nisa.tensor_tensor(dst=kept, data1=subtotal, data2=kept, op=nl.subtract, engine=nisa.gpsimd_engine)
    _add(dropped, dropped, kept)


def emit(old_flags, old_counts, dropped, truncated, new_flags, new_counts, mask, bit, column):
    """Commit the frame delta to a fresh diagnostic version in SBUF."""
    nisa.memset(dst=mask, value=0)
    nisa.tensor_tensor(dst=truncated, data1=dropped, data2=mask, op=nl.greater, engine=nisa.gpsimd_engine)
    nisa.tensor_scalar(dst=mask, data=truncated, op0=nl.multiply, operand0=bit, engine=nisa.vector_engine)
    nisa.tensor_tensor(dst=new_flags, data1=old_flags, data2=mask, op=nl.bitwise_or, engine=nisa.vector_engine)
    nisa.tensor_copy(dst=new_counts, src=old_counts, engine=nisa.vector_engine)
    _add(new_counts[:, :, :, column:column + 1], old_counts[:, :, :, column:column + 1], dropped)


def _build(model, group):
    contact = make_contact_layout(model)
    groups = _groups(contact)
    blocks = [stop - start for _, runs in groups for start, stop, _ in runs]
    bit = 1 << flags.bit('CONTACT_OVERFLOW')
    column = flags.counter_index('contact_overflow')
    counters = layout._counter_count(model)
    cx = _conv.Context(group)
    for width in (1, counters, 1, 1, 1, 1, 1, counters, 1, 1, max(blocks, default=1), max(blocks, default=1)):
        cx.temp(1, width, nl.int32)
    shapes = tuple(cx.shapes)
    inputs = shapes[:2] + (((128, group, 1, contact.npair),) if blocks else ())
    cx.instructions.update(Vector=7 + 2 * len(groups) + len(blocks), GpSimd=6 * len(blocks) + 4 * len(groups) + 2,
                           DMA=8 + len(blocks))

    @nki.jit
    def kernel(previous_flags, previous_counts, pair_count=None):
        slots = [nl.ndarray(shape, dtype=nl.int32, buffer=nl.sbuf) for shape in shapes]
        old_flags, old_counts, ncon, rejected, dropped, truncated, new_flags, new_counts = slots[:8]
        subtotal, partial, raw, clipped = slots[8:]
        nisa.dma_copy(dst=old_flags, src=previous_flags)
        nisa.dma_copy(dst=old_counts, src=previous_counts)
        for tile in (ncon, rejected, dropped):
            nisa.memset(dst=tile, value=0)
        for capacity, runs in groups:
            nisa.memset(dst=subtotal, value=0)
            for start, stop, limit in runs:
                source = raw[:, :, :, :stop - start]
                nisa.dma_copy(dst=source, src=pair_count[:, :, :, start:stop])
                emit_block(source, limit, clipped[:, :, :, :stop - start], subtotal, rejected, partial)
            emit_group(subtotal, capacity, partial, ncon, dropped)
        emit(old_flags, old_counts, dropped, truncated, new_flags, new_counts, partial, bit, column)
        outputs = []
        for tile in slots[2:8]:
            out = nl.ndarray(tile.shape, dtype=nl.int32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tile)
            outputs.append(out)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads[:len(inputs)], BINDING.writes, group, cx.instructions,
                        cx.peak, kernel, inputs, (np.int32,) * len(inputs))


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
