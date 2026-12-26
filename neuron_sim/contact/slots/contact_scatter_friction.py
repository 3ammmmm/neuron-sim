"""Scatter compact contact friction vectors using the resident forward slot map."""

import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_scatter_friction",
    summary="Scatter compact contact friction vectors into fixed slots using the resident forward map.",
    reference=(),
    kernel=("emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, friction, record_to_slot, contact_friction):
    """Borrow [R,5], int32 [1,R], [S,5]; return a caller-owned [S,5].

    Each retained record owns a distinct absolute slot in its environment;
    dropped and padded records have slot -1. Lower with execute_ops.
    """
    records, width = friction.shape
    slots, components = contact_friction.shape
    if width != 5 or components != 5 or record_to_slot.shape != (1, records):
        raise ValueError('expected friction[R,5], record_to_slot[1,R], contact_friction[S,5]')
    result = cx.temp(slots, 5)
    if slots:
        cx.issue('copy', result, contact_friction)
    if not slots or not records:
        return result

    ordinal = cx.temp(slots, 1, nl.int32)
    match = cx.temp(slots, 1, nl.uint32)
    for slot in range(slots):
        row = ordinal.rows(slot, 1)
        cx.issue('fill', row, row, slot)
    for record in range(records):
        target = record_to_slot.cols(record)
        source = friction.rows(record, 1)
        cx.ops.append(('friction_match', match.ref(), ordinal.ref(), target.ref()))
        cx.ops.append(('friction_write', result.ref(), source.ref(), match.ref()))
        cx.instructions['Vector'] += 2
    cx.release(match)
    cx.release(ordinal)
    return result


def execute_ops(tiles, ops, lower=_conv.execute_ops):
    for op, dest, left, right in ops:
        if op not in ('friction_match', 'friction_write'):
            lower(tiles, ((op, dest, left, right),))
            continue
        dst, source, other = (_conv._view(tiles, ref) for ref in (dest, left, right))
        if op == 'friction_match':
            nisa.tensor_tensor(dst=dst, data1=source, data2=other.broadcast(2, dst.shape[2]),
                               op=nl.equal, engine=nisa.vector_engine)
        else:
            nisa.tensor_copy_predicated(dst=dst, src=source.broadcast(2, dst.shape[2]),
                                        predicate=other.broadcast(3, dst.shape[3]))
