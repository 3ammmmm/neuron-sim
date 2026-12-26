"""Inline raw force-row lookup for assembled contacts in fixed-slot order."""

import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.contact.slots.contact_sensor_gather import execute_ops as execute_ops

OPERATOR = Operator(
    name="contact_slot_force_rows",
    summary="Inline raw force-row lookup for assembled contacts in fixed-slot order.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
    pattern="emitter",
)


def emit(cx, candidate, start, stop, force, width):
    """Borrow int32 slot columns and a float32 row column; return owned [slot,width] tiles.

    An occupied slot (candidate >= 0) supplies its active half-open range in
    force, of length at most width. Empty ranges and negative starts are inactive.
    Each unused component returns (index=-1, valid=0, raw_force=+0).
    """
    slots = candidate.shape[0]
    rows = force.shape[0]
    if any(col.shape != (slots, 1) or cx.dtypes[col.slot] != nl.int32 for col in (candidate, start, stop)):
        raise ValueError('expected matching int32 fixed-slot columns')
    if width < 0 or force.shape != (rows, 1) or cx.dtypes[force.slot] != nl.float32:
        raise ValueError('expected nonnegative width and float32 row forces')
    index, valid, raw = (cx.temp(slots, width, dtype) for dtype in (nl.int32, nl.int32, nl.float32))
    if not slots or not width:
        return index, valid, raw
    cx.issue('fill', index, index, -1)
    if not rows:
        cx.issue('fill', valid, valid, 0)
        cx.issue('fill', raw, raw, 0)
        return index, valid, raw

    occupied, address = (cx.temp(slots, 1, nl.int32) for _ in range(2))
    cx.issue('ge', occupied, candidate, 0)
    cx.issue('ge', address, start, 0)
    cx.issue('mul', occupied, occupied, address)
    for offset in range(width):
        live = valid.cols(offset)
        cx.issue('offset', address, start, offset)
        cx.issue('greater', live, stop, address)
        cx.issue('mul', live, live, occupied)
        cx.issue('copy_if', index.cols(offset), address, live)
    cx.release(address)
    cx.release(occupied)

    safe = cx.temp(slots, width, nl.uint32)
    cx.issue('offset', safe, index, 1)
    table = cx.temp(rows + 1, 1)
    cx.issue('copy', table.rows(1, rows), force)
    sentinel = table.rows(0, 1)
    cx.issue('fill', sentinel, sentinel, 0)
    cx.ops.append(('contact_gather', raw.ref(), table.ref(), safe.ref()))
    cx.instructions['GpSimd'] += cx.G
    cx.release(table)
    cx.release(safe)
    return index, valid, raw
