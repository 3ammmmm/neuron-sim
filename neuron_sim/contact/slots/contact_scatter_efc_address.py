"""Exchange packed contact row starts into the current frame's fixed slots."""

import nki.language as nl

from neuron_sim.contact.slots.merge_contact_group_maps import execute_ops as execute_ops
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_scatter_efc_address",
    summary="Exchange packed contact constraint row starts into the current frame's fixed slots.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, efc_address, slot_to_record):
    """Borrow int32 [1,R] addresses and [1,S] slot map; return an owned [1,S] tile."""
    result = cx.temp(*slot_to_record.shape, nl.int32)
    if not result.shape[1]:
        return result
    cx.issue('fill', result, result, -1)
    if efc_address.shape[1]:
        match = cx.temp(*result.shape, nl.int32)
        for record in range(efc_address.shape[1]):
            cx.ops.append(('local_eq', match.ref(), slot_to_record.ref(), record))
            cx.ops.append(('copy_row_if', result.ref(), efc_address.cols(record).ref(), match.ref()))
            cx.instructions['Vector'] += 2
        cx.release(match)
    return result
