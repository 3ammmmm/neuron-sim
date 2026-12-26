"""Scatter both compact solver parameter fields using the current resident slot map."""

import nki.language as nl

from neuron_sim.contact.slots.contact_scatter_friction import execute_ops as execute_ops
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_solver_params_scatter",
    summary="Scatter compact solref and solimp contact rows into copies of the fixed-slot fields.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
    pattern="emitter",
)


def emit(cx, solref, solimp, record_to_slot, contact_solref, contact_solimp):
    """Borrow the five input tiles; return owned [S,2] and [S,5] slot fields.

    The merged slot map supplies a distinct absolute slot per retained record in each lane.
    A -1 record matches no slot. No map or field contents survive the frame.
    """
    records, slots = solref.shape[0], contact_solref.shape[0]
    if (solref.shape != (records, 2) or solimp.shape != (records, 5) or record_to_slot.shape != (1, records)
            or contact_solref.shape != (slots, 2) or contact_solimp.shape != (slots, 5)):
        raise ValueError('expected [R,2], [R,5], [1,R], [S,2], [S,5]')

    ref_slots, imp_slots = cx.temp(slots, 2), cx.temp(slots, 5)
    if slots:
        cx.issue('copy', ref_slots, contact_solref)
        cx.issue('copy', imp_slots, contact_solimp)
    if not slots or not records:
        return ref_slots, imp_slots

    ordinal = cx.temp(slots, 1, nl.int32)
    match = cx.temp(slots, 1, nl.uint32)
    for slot in range(slots):
        row = ordinal.rows(slot, 1)
        cx.issue('fill', row, row, slot)
    for record in range(records):
        target = record_to_slot.cols(record)
        cx.ops.append(('friction_match', match.ref(), ordinal.ref(), target.ref()))
        for dest, packed in ((ref_slots, solref), (imp_slots, solimp)):
            cx.ops.append(('friction_write', dest.ref(), packed.rows(record, 1).ref(), match.ref()))
        cx.instructions['Vector'] += 3
    cx.release(match)
    cx.release(ordinal)
    return ref_slots, imp_slots
