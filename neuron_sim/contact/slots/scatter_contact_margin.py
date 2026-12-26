"""Exchange compact inclusion margins using this frame's resident forward map."""

import nki.language as nl

from neuron_sim.contact.slots.contact_scatter_friction import execute_ops as execute_ops
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="scatter_contact_margin",
    summary="Scatter compact contact inclusion margins into fixed slots, with zero in unclaimed slots.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
    pattern="emitter",
)


def emit(cx, includemargin, record_to_slot, nslot):
    """Borrow float32 [R,1] and int32 [1,R]; return an owned float32 [S,1].

    Nonnegative targets are distinct absolute slots within each environment.
    A dropped or padded record (-1) writes nothing; unclaimed slots are zero.
    """
    records, width = includemargin.shape
    if width != 1 or record_to_slot.shape != (1, records):
        raise ValueError('expected includemargin[R,1], record_to_slot[1,R]')
    result = cx.temp(nslot, 1)
    if not nslot:
        return result
    cx.issue('fill', result, result, 0)
    if not records:
        return result

    ordinal = cx.temp(nslot, 1, nl.int32)
    match = cx.temp(nslot, 1, nl.uint32)
    for slot in range(nslot):
        row = ordinal.rows(slot, 1)
        cx.issue('fill', row, row, slot)
    for record in range(records):
        target = record_to_slot.cols(record)
        source = includemargin.rows(record, 1)
        cx.ops.append(('friction_match', match.ref(), ordinal.ref(), target.ref()))
        cx.ops.append(('friction_write', result.ref(), source.ref(), match.ref()))
        cx.instructions['Vector'] += 2
    cx.release(match)
    cx.release(ordinal)
    return result
