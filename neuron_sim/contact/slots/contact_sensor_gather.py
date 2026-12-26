"""Gather already selected contact fields in the caller's SBUF context."""

import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv

OPERATOR = Operator(
    name="contact_sensor_gather",
    summary="Gather selected contact slot fields into per-sensor tiles inside the caller's kernel context.",
    reference=(),
    kernel=("emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
    pattern="emitter",
)


def emit(cx, valid, index, *fields):
    """Borrow [S,1] flags/slot indices and [K,width] fields; return owned [S,width] tiles.

    Flags are canonical 0/1 in a 32-bit tile. Flatten each field's trailing dimensions
    into width. An invalid index is ignored, and so is a valid index outside [0,K)
    (for one, a "not found" sentinel of a diverged row): both read zeros, and no index
    ever reaches past this lane's own table into another environment's rows.
    Lower the caller's stream with execute_ops.
    """
    sensors, columns = index.shape
    if valid.shape != index.shape or columns != 1 or cx.dtypes[index.slot] not in (nl.int32, nl.uint32):
        raise ValueError('expected validity and integer slot index per sensor')
    if cx.dtypes[valid.slot] not in (nl.float32, nl.uint32, nl.int32):
        raise ValueError('expected a 32-bit predicate tile')
    if not fields:
        return ()
    count = fields[0].shape[0]
    if any(field.shape[0] != count for field in fields):
        raise ValueError('record fields must have the same slot count')
    outputs = tuple(cx.temp(sensors, field.shape[1], cx.dtypes[field.slot]) for field in fields)
    if not sensors or not count:
        for out in outputs:
            if sensors and out.shape[1]:
                cx.issue('fill', out, out, 0)
        return outputs

    selected = cx.temp(sensors, 1, cx.dtypes[index.slot])
    cx.issue('fill', selected, selected, count)
    cx.issue('copy_if', selected, index, valid)
    inside = cx.binary('lt', selected, count)
    nonnegative = cx.binary('ge', selected, 0)
    cx.issue('mul', inside, inside, nonnegative)
    cx.release(nonnegative)
    safe = cx.temp(sensors, 1, cx.dtypes[index.slot])
    cx.issue('fill', safe, safe, count)
    cx.issue('copy_if', safe, selected, inside)
    cx.release(inside)
    cx.release(selected)
    for width in dict.fromkeys(field.shape[1] for field in fields if field.shape[1]):
        offsets = cx.temp(sensors, width, nl.uint32)
        for component in range(width):
            cx.ops.append(('contact_offset', offsets.cols(component).ref(), safe.ref(), (width, component)))
            cx.instructions['Vector'] += 1
        for field, out in zip(fields, outputs, strict=True):
            if field.shape[1] != width:
                continue
            table = cx.temp(count + 1, width, cx.dtypes[field.slot])
            cx.issue('copy', table.rows(0, count), field)
            zero = table.rows(count, 1)
            cx.issue('fill', zero, zero, 0)
            cx.ops.append(('contact_gather', out.ref(), table.ref(), offsets.ref()))
            cx.instructions['GpSimd'] += cx.G
            cx.release(table)
        cx.release(offsets)
    cx.release(safe)
    return outputs


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for op, dst, left, right in ops:
        if op == 'contact_offset':
            width, component = right
            nisa.tensor_scalar(dst=_conv._view(slots, dst), data=_conv._view(slots, left),
                               op0=nl.multiply, operand0=width, op1=nl.add, operand1=component,
                               engine=nisa.vector_engine)
        elif op == 'contact_gather':
            source = slots[left[0]]
            partitions, groups, rows, width = source.shape
            size = rows * width
            pattern = ((groups * size, partitions), (1, size))
            for group in range(slots[dst[0]].shape[1]):
                data = source.ap(pattern=pattern, offset=group * size)
                nisa.nc_n_gather(dst=slots[dst[0]][:, group, :, :], data=data,
                                 indices=slots[right[0]][:, group, :, :])
        else:
            lower(slots, ((op, dst, left, right),))
