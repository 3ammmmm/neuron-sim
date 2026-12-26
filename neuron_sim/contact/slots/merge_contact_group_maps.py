"""Compose resident group slot maps with per-environment original record IDs."""

import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv

OPERATOR = Operator(
    name="merge_contact_group_maps",
    summary="Merge per-group local slot maps into one slot-to-record and record-to-slot map pair.",
    reference=(),
    kernel=("execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
    pattern="emitter",
)


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for op, dst, left, right in ops:
        if op not in ('local_eq', 'copy_row_if', 'record_eq'):
            lower(slots, ((op, dst, left, right),))
            continue
        dest, source = _conv._view(slots, dst), _conv._view(slots, left)
        if op == 'local_eq':
            nisa.tensor_scalar(dst=dest, data=source, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'copy_row_if':
            nisa.tensor_copy_predicated(dst=dest, src=source.broadcast(3, dest.shape[3]),
                                        predicate=_conv._view(slots, right).view(nl.uint32))
        else:
            row = _conv._view(slots, right).broadcast(3, dest.shape[3])
            nisa.tensor_tensor(dst=dest, data1=source, data2=row, op=nl.equal, engine=nisa.vector_engine)


def emit(cx, nslot, nrecord, groups):
    """Return owned int32 [1,nslot], [1,nrecord] tiles. nrecord is the packed capacity.

    Each disjoint group supplies (first_slot, slot_to_local[1,S], local_to_record[1,R]).
    Retained local indices name unique valid original rows; -1 denotes an empty slot.
    """
    forward, reverse = (cx.temp(1, size, nl.int32) for size in (nslot, nrecord))
    for table in (forward, reverse):
        if table.shape[1]:
            cx.issue('fill', table, table, -1)

    ordinal, mask, value = (cx.temp(1, nrecord, nl.int32) for _ in range(3))
    for row in range(nrecord):
        cx.issue('fill', ordinal.cols(row), ordinal.cols(row), row)

    for first, local, original in groups:
        width = local.shape[1]
        if not width or not original.shape[1] or not nrecord:
            continue
        section = forward.cols(first, width)
        match = cx.temp(1, width, nl.int32)
        for row in range(original.shape[1]):
            cx.ops.append(('local_eq', match.ref(), local.ref(), row))
            cx.ops.append(('copy_row_if', section.ref(), original.cols(row).ref(), match.ref()))
            cx.instructions['Vector'] += 2
        cx.release(match)

        for slot in range(width):
            cx.ops.append(('record_eq', mask.ref(), ordinal.ref(), section.cols(slot).ref()))
            cx.instructions['Vector'] += 1
            cx.issue('fill', value, value, int(first + slot))
            cx.issue('copy_if', reverse, value, mask)

    for tile in (ordinal, mask, value):
        cx.release(tile)
    return forward, reverse
