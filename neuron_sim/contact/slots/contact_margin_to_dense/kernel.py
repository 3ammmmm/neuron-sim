"""Read resident inclusion margins in this frame's original contact order."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.core.contact_gather_geometry import execute_ops as execute_ops
from neuron_sim.types import Binding

BINDING = Binding('contact_margin_to_dense', ('contact_includemargin', 'record_to_slot'),
                  ('ncon', 'dense_includemargin'))


def emit(cx, contact_includemargin, record_to_slot):
    """Borrow [S,1] and [1,R]; return owned count and zero-tailed [min(S,R),1]."""
    slots, width = contact_includemargin.shape
    rows, records = record_to_slot.shape
    if (width != 1 or rows != 1 or cx.dtypes[contact_includemargin.slot] != nl.float32
            or cx.dtypes[record_to_slot.slot] != nl.int32):
        raise ValueError('expected float32 contact_includemargin[S,1] and int32 record_to_slot[1,R]')

    capacity = min(records, slots)
    count = cx.temp(1, 1, nl.int32)
    cx.issue('fill', count, count, 0)
    if not capacity:
        return count, cx.temp(0, 1)

    index, ordinal, match = (cx.temp(capacity, 1, nl.int32) for _ in range(3))
    cx.issue('fill', index, index, -1)
    for row in range(capacity):
        rank = ordinal.rows(row, 1)
        cx.issue('fill', rank, rank, row)
    keep = cx.temp(1, 1, nl.int32)
    for record in range(records):
        slot = record_to_slot.cols(record)
        cx.ops.append(('rank_matches', match.ref(), count.ref(), ordinal.ref()))
        cx.ops.append(('place_slot', index.ref(), slot.ref(), match.ref()))
        cx.instructions['Vector'] += 2
        cx.issue('ge', keep, slot, 0)
        cx.issue('add', count, count, keep)
    cx.release(keep)
    cx.release(ordinal)
    cx.issue('ge', match, index, 0)
    margins, = gather.emit(cx, match, index, contact_includemargin)
    cx.release(match)
    cx.release(index)
    return count, margins


def _build(slots, records, group):
    cx = _conv.Context(group)
    field = cx.temp(max(1, slots), 1)
    mapping = cx.temp(1, max(1, records), nl.int32)
    if slots and records:
        count, margins = emit(cx, field, mapping)
    else:
        count, margins = cx.temp(1, 1, nl.int32), cx.temp(1, 1)
        for output in (count, margins):
            cx.issue('fill', output, output, 0)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(contact_includemargin, record_to_slot):
        tiles = [nl.ndarray(shape, types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        if slots and records:
            nisa.dma_copy(dst=tiles[field.slot], src=contact_includemargin)
            nisa.dma_copy(dst=tiles[mapping.slot], src=record_to_slot)
        execute_ops(tiles, ops)
        outputs = []
        for target in (count.slot, margins.slot):
            result = nl.ndarray(shapes[target], types[target], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[target])
            outputs.append(result)
        return tuple(outputs)

    cx.instructions['DMA'] += 4 if slots and records else 2
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.peak, kernel, shapes[:2], (np.float32, np.int32))


def build(m, G=1, nrecord=None):
    """Specialize private ports by capacity only; empty axes use one physical element."""
    slots = make_contact_layout(m).ncon_max
    records = slots if nrecord is None else nrecord
    if records < 0:
        raise ValueError('nrecord must be nonnegative')
    return m.cache((__name__, G, records), lambda: _build(slots, records, G))
