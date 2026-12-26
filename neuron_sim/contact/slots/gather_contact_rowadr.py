"""Gather fixed-slot row starts in original-contact order."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots import contact_scatter_efc_address as _contact_scatter_efc_address
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.slots.contact_scatter_efc_address import execute_ops as execute_ops
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="gather_contact_rowadr",
    summary="Gather each original contact record's constraint row start from its fixed slot.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('gather_contact_rowadr', ('efc_address', 'record_to_slot'), ('dense_efc_address',))


def emit(cx, efc_address, record_to_slot):
    """Borrow int32 [1,S] addresses and [1,R] inverse map; return owned [1,R]."""
    for tile in (efc_address, record_to_slot):
        if tile.shape[0] != 1 or cx.dtypes[tile.slot] != nl.int32:
            raise ValueError('expected int32 row tiles')
    return _contact_scatter_efc_address.emit(cx, efc_address, record_to_slot)


def _build(nslot, nrecord, group):
    cx = _conv.Context(group)
    address, mapping = (cx.temp(1, max(1, size), nl.int32) for size in (nslot, nrecord))
    if nrecord:
        output = emit(cx, address.cols(0, nslot), mapping)
    else:
        output = cx.temp(1, 1, nl.int32)
        cx.issue('fill', output, output, -1)
    result = output.slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(efc_address, record_to_slot):
        tiles = [nl.ndarray(shape, nl.int32, buffer=nl.sbuf) for shape in shapes]
        if nslot and nrecord:
            nisa.dma_copy(dst=tiles[address.slot], src=efc_address)
            nisa.dma_copy(dst=tiles[mapping.slot], src=record_to_slot)
        execute_ops(tiles, ops)
        out = nl.ndarray(shapes[result], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=tiles[result])
        return (out,)

    cx.instructions['DMA'] += 3 if nslot and nrecord else 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.peak, kernel, shapes[:2], (np.int32, np.int32))


def build(m, G=1, nrecord=None):
    """Build private query ports. Zero-width tables use one ignored physical column."""
    nslot = make_contact_layout(m).ncon_max
    width = nslot if nrecord is None else nrecord
    return m.cache((__name__, G, width), lambda: _build(nslot, width, G))
