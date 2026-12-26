"""Inline reconstruction from given slots and disjoint active row intervals."""

import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_row_owner",
    summary="Assign each constraint row the fixed contact slot whose active row interval covers it.",
    reference=(),
    kernel=("emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, slots, starts, stops, nrow):
    """Borrow three int32 [K,1] columns; return owned int32 [R,1] owner and valid.

    Each active record has a nonnegative fixed slot and a half-open [start,stop)
    interval in the caller's row space. Empty records use an empty interval.
    Uncovered (including non-contact) rows return (-1,0), regardless of order.
    """
    count = slots.shape[0]
    for column in (slots, starts, stops):
        if column.shape != (count, 1) or cx.dtypes[column.slot] != nl.int32:
            raise ValueError('expected three matching int32 [K,1] columns')
    if nrow < 0:
        raise ValueError('negative row capacity')
    owner, valid = (cx.temp(nrow, 1, nl.int32) for _ in range(2))
    if not nrow:
        return owner, valid
    cx.issue('fill', owner, owner, -1)
    if count:
        rows, mask = (cx.temp(nrow, 1, nl.int32) for _ in range(2))
        cx.ops.append(('owner_iota', rows.slot, None, None))
        cx.instructions['GpSimd'] += 1

        def issue(op, dest, left, column, index):
            cx.ops.append((op, dest.slot, left.slot, column.rows(index, 1).ref()))
            cx.instructions['Vector'] += 1

        for index in range(count):
            issue('owner_ge', mask, rows, starts, index)
            issue('owner_lt', valid, rows, stops, index)
            cx.issue('mul', mask, mask, valid)
            issue('owner_write', owner, mask, slots, index)
        cx.release(mask)
        cx.release(rows)
    cx.issue('ge', valid, owner, 0)
    return owner, valid


def execute_ops(tiles, ops, lower=_conv.execute_ops):
    """Lower interval operations in place in the caller's instruction stream."""
    for op, dst, left, right in ops:
        if op == 'owner_iota':
            _, groups, rows, _ = tiles[dst].shape
            nisa.iota(dst=tiles[dst], pattern=[[0, groups], [1, rows]], offset=0)
        elif op in ('owner_ge', 'owner_lt', 'owner_write'):
            column, first, _, col, _ = right
            _, groups, height, width = tiles[column].shape
            pitch = height * width
            value = tiles[column].ap(pattern=[[groups * pitch, 128], [pitch, groups], [0, tiles[dst].shape[2]],
                                              [1, 1]], offset=first * width + col)
            if op == 'owner_write':
                nisa.tensor_copy_predicated(dst=tiles[dst], src=value, predicate=tiles[left].view(nl.uint32))
            else:
                func = nl.less if op == 'owner_lt' else nl.greater_equal
                nisa.tensor_tensor(dst=tiles[dst], data1=tiles[left], data2=value, op=func, engine=nisa.vector_engine)
        else:
            lower(tiles, ((op, dst, left, right),))
