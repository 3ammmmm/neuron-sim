"""Read this frame's slot dimensions in retained C contact order."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.slots import gather_contact_rowadr as _gather_contact_rowadr
from neuron_sim.contact.slots.merge_contact_group_maps import execute_ops
from neuron_sim.types import Binding

BINDING = Binding('contact_dim_to_dense', ('contact_dim', 'record_to_slot'), ('dense_dim', 'dense_count'))


def emit(cx, contact_dim, record_to_slot):
    """Return owned int32 tiles: dense dimensions (-1 tail) and the retained count.

    Each record writes at the current count. A dropped record writes -1 and
    does not advance, leaving that column available for the next real record.
    """
    width = record_to_slot.shape[1]
    records = _gather_contact_rowadr.emit(cx, contact_dim, record_to_slot)
    dense = cx.temp(1, width, nl.int32)
    count = cx.temp(1, 1, nl.int32)
    cx.issue('fill', count, count, 0)
    if width:
        cx.issue('fill', dense, dense, -1)
    if width and contact_dim.shape[1]:
        ordinal, mask = (cx.temp(1, width, nl.int32) for _ in range(2))
        valid = cx.temp(1, width, nl.int32)
        cx.issue('ge', valid, record_to_slot, 0)
        for column in range(width):
            cx.issue('fill', ordinal.cols(column), ordinal.cols(column), column)
        for column in range(width):
            cx.ops.append(('record_eq', mask.ref(), ordinal.ref(), count.ref()))
            cx.ops.append(('copy_row_if', dense.ref(), records.cols(column).ref(), mask.ref()))
            cx.instructions['Vector'] += 2
            cx.issue('add', count, count, valid.cols(column))
        for tile in (ordinal, mask, valid):
            cx.release(tile)
    cx.release(records)
    return dense, count


def _build(nslot, nrecord, group):
    cx = _conv.Context(group)
    fixed, mapping = (cx.temp(1, max(1, width), nl.int32) for width in (nslot, nrecord))
    if nslot and nrecord:
        dense, count = emit(cx, fixed, mapping)
    else:
        dense = cx.temp(*mapping.shape, nl.int32)
        count = cx.temp(1, 1, nl.int32)
        cx.issue('fill', dense, dense, -1)
        cx.issue('fill', count, count, 0)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(contact_dim, record_to_slot):
        tiles = [nl.ndarray(shape, nl.int32, buffer=nl.sbuf) for shape in shapes]
        if nslot and nrecord:
            nisa.dma_copy(dst=tiles[fixed.slot], src=contact_dim)
            nisa.dma_copy(dst=tiles[mapping.slot], src=record_to_slot)
        execute_ops(tiles, ops)
        outputs = []
        for index in (dense.slot, count.slot):
            result = nl.ndarray(shapes[index], nl.int32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[index])
            outputs.append(result)
        return tuple(outputs)

    cx.instructions['DMA'] += 4 if nslot and nrecord else 2
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.peak, kernel, shapes[:2], (np.int32, np.int32))


def build(m, G=1, nrecord=None):
    layout = make_contact_layout(m)
    width = layout.ncand if nrecord is None else nrecord
    if width < 0:
        raise ValueError('packed capacity cannot be negative')
    return m.cache((__name__, G, width), lambda: _build(layout.ncon_max, width, G))
