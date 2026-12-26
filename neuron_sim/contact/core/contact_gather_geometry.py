"""Restore whole fixed-slot records in the order of a resident slot inverse map."""

import nki.isa as nisa
import nki.language as nl

from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_gather_geometry",
    summary="Gather fixed-slot contact geometry records in the order of a resident record-to-slot map.",
    reference=(),
    kernel=("execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for op, dst, left, right in ops:
        if op in ('rank_matches', 'place_slot'):
            dest = _conv._view(slots, dst)
            source = _conv._view(slots, left).broadcast(2, dest.shape[2])
            other = _conv._view(slots, right)
            if op == 'rank_matches':
                nisa.tensor_tensor(dst=dest, data1=source, data2=other, op=nl.equal, engine=nisa.vector_engine)
            else:
                nisa.tensor_copy_predicated(dst=dest, src=source, predicate=other.view(nl.uint32))
        else:
            gather.execute_ops(slots, ((op, dst, left, right),), lower)


def emit(cx, record_to_slot, contact_geom, contact_dist, contact_pos, contact_frame):
    """Borrow [1,R] inverse and [S,2/1/3/9] fields. Return count and four owned dense tiles.

    Nonnegative entries name distinct live slots; -1 marks dropped or padded rows.
    Each field has min(R,S) rows, zero filled after the per-environment count.
    """
    slots = contact_geom.shape[0]
    fields = contact_geom, contact_dist, contact_pos, contact_frame
    if (record_to_slot.shape[0] != 1 or cx.dtypes[record_to_slot.slot] != nl.int32
            or any(field.shape != (slots, width) for field, width in zip(fields, (2, 1, 3, 9), strict=True))):
        raise ValueError('expected a slot inverse map and four complete fixed-slot geometry fields')
    records = record_to_slot.shape[1]
    capacity = min(records, slots)
    count = cx.temp(1, 1, nl.int32)
    cx.issue('fill', count, count, 0)
    if not capacity:
        return (count, *(cx.temp(0, field.shape[1], cx.dtypes[field.slot]) for field in fields))

    index, ordinal, mask = (cx.temp(capacity, 1, nl.int32) for _ in range(3))
    cx.issue('fill', index, index, -1)
    for row in range(capacity):
        cx.issue('fill', ordinal.rows(row, 1), ordinal.rows(row, 1), row)
    keep = cx.temp(1, 1, nl.int32)
    for row in range(records):
        slot = record_to_slot.cols(row)
        cx.ops.append(('rank_matches', mask.ref(), count.ref(), ordinal.ref()))
        cx.ops.append(('place_slot', index.ref(), slot.ref(), mask.ref()))
        cx.instructions['Vector'] += 2
        cx.issue('ge', keep, slot, 0)
        cx.issue('add', count, count, keep)
    cx.release(keep)
    cx.release(ordinal)
    cx.issue('ge', mask, index, 0)
    outputs = gather.emit(cx, mask, index, *fields)
    cx.release(mask)
    cx.release(index)
    return (count, *outputs)
