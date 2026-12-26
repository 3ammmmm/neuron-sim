"""Exchange packed contact dimensions using this frame's merged slot-to-record map."""

from itertools import groupby

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.slots.merge_contact_group_maps import execute_ops
from neuron_sim.ops.operator import Operator
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="scatter_contact_dim",
    summary="Write packed contact dimensions into fixed slots, with layout defaults in unclaimed slots.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('scatter_contact_dim', ('packed_dim', 'slot_to_record'), ('contact_dim',))


def emit(cx, packed_dim, slot_to_record, layout_dim):
    """Borrow int32 [1,R], [1,S] and static layout defaults; return owned int32 [1,S]."""
    if packed_dim.shape[0] != 1 or slot_to_record.shape != (1, len(layout_dim)):
        raise ValueError('expected [1,R] dimensions and [1,S] slot map matching the layout')
    if any(cx.dtypes[tile.slot] != nl.int32 for tile in (packed_dim, slot_to_record)):
        raise ValueError('contact dimensions and slot map must be int32')
    result = cx.temp(*slot_to_record.shape, nl.int32)
    first = 0
    for dim, run in groupby(layout_dim):
        width = sum(1 for _ in run)
        section = result.cols(first, width)
        cx.issue('fill', section, section, int(dim))
        first += width
    if first and packed_dim.shape[1]:
        match = cx.temp(*result.shape, nl.int32)
        for record in range(packed_dim.shape[1]):
            cx.ops.append(('local_eq', match.ref(), slot_to_record.ref(), record))
            cx.ops.append(('copy_row_if', result.ref(), packed_dim.cols(record).ref(), match.ref()))
            cx.instructions['Vector'] += 2
        cx.release(match)
    return result


def _build(layout, group, nrecord):
    cx = _conv.Context(group)
    packed, mapping = (cx.temp(1, width, nl.int32) for width in (max(1, nrecord), layout.ncon_max))
    result = emit(cx, packed.cols(0, nrecord), mapping, layout.contact_dim)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(packed_dim, slot_to_record):
        tiles = [nl.ndarray(shape, nl.int32, buffer=nl.sbuf) for shape in shapes]
        if nrecord:
            nisa.dma_copy(dst=tiles[packed.slot], src=packed_dim)
            nisa.dma_copy(dst=tiles[mapping.slot], src=slot_to_record)
        execute_ops(tiles, ops)
        output = nl.ndarray(shapes[result.slot], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tiles[result.slot])
        return (output,)

    cx.instructions['DMA'] += 1 + 2 * bool(nrecord)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:2], (np.int32, np.int32))


def build(m, G=1, nrecord=None):
    """Build a private leaf. R defaults to ncand; R=0 has one unread physical column."""
    layout = make_contact_layout(m)
    capacity = layout.ncand if nrecord is None else nrecord
    if capacity < 0:
        raise ValueError('packed capacity cannot be negative')
    return m.cache((__name__, G, capacity), lambda: _build(layout, G, capacity))
