"""Place complete packed contact records in the slots selected by the slot map."""

import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.runtime import conv as _conv


def execute_ops(tiles, ops, lower=_conv.execute_ops):
    for op, dest, left, right in ops:
        if op == 'geometry_slot_column':
            slot, row, _, start, stop = left
            parts, groups, height, width = tiles[slot].shape
            pitch = height * width
            pattern = ((groups * pitch, parts), (pitch, groups), (1, stop - start), (1, 1))
            source = tiles[slot].ap(pattern=pattern, offset=row * width + start)
            nisa.tensor_copy(dst=_conv._view(tiles, dest), src=source, engine=nisa.vector_engine)
        else:
            gather.execute_ops(tiles, ((op, dest, left, right),), lower)


def emit(cx, slot_to_record, target_cand, target_geom, geom, dist, pos, frame):
    """Borrow map/candidates [1,S], target pairs [S,2], and C rows [R,2/1/3/9].

    Return owned ncon, contact_cand, contact_geom/dist/pos/frame. The caller
    supplies a current candidate for each mapped slot and a valid row or -1.
    """
    slots, records = slot_to_record.shape[1], geom.shape[0]
    fields = geom, dist, pos, frame
    if (slot_to_record.shape != (1, slots) or target_cand.shape != (1, slots) or target_geom.shape != (slots, 2)
            or any(field.shape != (records, width) for field, width in zip(fields, (2, 1, 3, 9), strict=True))
            or any(cx.dtypes[tile.slot] != nl.int32 for tile in (slot_to_record, target_cand, target_geom, geom))
            or any(cx.dtypes[tile.slot] != nl.float32 for tile in (dist, pos, frame))):
        raise ValueError('expected a slot map, slot layout, and complete packed geometry records')

    count, cand = cx.temp(1, 1, nl.int32), cx.temp(1, slots, nl.int32)
    if not slots:
        cx.issue('fill', count, count, 0)
        return (count, cand, *(cx.temp(0, field.shape[1], cx.dtypes[field.slot]) for field in fields))

    active = cx.temp(1, slots, nl.int32)
    cx.issue('ge', active, slot_to_record, 0)
    cx.issue('sum_cols', count, active)
    cx.issue('fill', cand, cand, -1)
    cx.issue('copy_if', cand, target_cand, active)
    cx.release(active)

    index, mask = (cx.temp(slots, 1, nl.int32) for _ in range(2))
    cx.ops.append(('geometry_slot_column', index.ref(), slot_to_record.ref(), None))
    cx.instructions['Vector'] += 1
    cx.issue('ge', mask, index, 0)
    pairs, distances, positions, frames = gather.emit(cx, mask, index, *fields)
    cx.issue('lt', mask, index, 0)
    cx.release(index)
    for component in range(2):
        cx.issue('copy_if', pairs.cols(component), target_geom.cols(component), mask)
    sentinel = cx.temp(slots, 1)
    cx.issue('fill', sentinel, sentinel, CONTACT_INACTIVE_DIST)
    cx.issue('copy_if', distances, sentinel, mask)
    cx.release(sentinel)
    cx.release(mask)
    return count, cand, pairs, distances, positions, frames
