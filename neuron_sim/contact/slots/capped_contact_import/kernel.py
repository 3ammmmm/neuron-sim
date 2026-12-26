# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_driver.py (MuJoCo 4.1.0).
# Changes: gather packed C rows.
"""Import one capped condim group in the producer's Context."""

import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.slots import capped_contact_reverse_map as reverse
from neuron_sim.contact.core.contact_compact import kernel as compact
from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.runtime import conv as _conv

_WIDTH = {**compact._WIDTH, 'efc_address': 1}


def execute_ops(tiles, ops, lower=_conv.execute_ops):
    for instruction in ops:
        op, dst, left, right = instruction
        if op == 'import_sum_rows':
            nisa.tensor_reduce(dst=_conv._view(tiles, dst), data=_conv._view(tiles, left).permute((0, 1, 3, 2)),
                               axis=(3,), op=nl.add, engine=nisa.vector_engine)
        elif op == 'import_write':
            target, source, mask = (_conv._view(tiles, ref) for ref in (dst, left, right))
            predicate = mask.view(nl.uint32).broadcast(3, target.shape[3])
            nisa.tensor_copy_predicated(dst=target, src=source, predicate=predicate)
        else:
            handler = (reverse if op.startswith('reverse_') else gather if op.startswith('contact_') else
                       compact)
            handler.execute_ops(tiles, (instruction,), lower)


def _sum(cx, total, column):
    cx.ops.append(('import_sum_rows', total.ref(), column.ref(), None))
    cx.instructions['Vector'] += 1


def _select(cx, available, dist, capacity, best):
    rows = dist.shape[0]
    ordinal, masked, tied = (cx.temp(rows, 1) for _ in range(3))
    indices, retained = cx.temp(capacity, 1, nl.int32), cx.temp(capacity, 1)
    for row in range(rows):
        cx.issue('fill', ordinal.rows(row, 1), ordinal.rows(row, 1), row)
    for offset in range(capacity):
        cx.issue('fill', masked, masked, float('inf'))
        cx.issue('copy_if', masked, dist, available)
        reverse._op(cx, 'reverse_min', best, masked)
        reverse._op(cx, 'reverse_equal', tied, masked, best)
        cx.issue('mul', tied, tied, available)
        cx.issue('fill', masked, masked, rows)
        cx.issue('copy_if', masked, ordinal, tied)
        reverse._op(cx, 'reverse_min', best, masked)
        reverse._op(cx, 'reverse_equal', tied, ordinal, best)
        cx.issue('sub', available, available, tied)
        cx.issue('copy', indices.rows(offset, 1), best)
        cx.issue('lt', retained.rows(offset, 1), best, rows)
    for tile in (ordinal, masked, tied):
        cx.release(tile)
    return indices, retained


def _overflow(cx, dropped, flag_word, overflow_count):
    delta = cx.temp(1, 1, nl.int32)
    cx.issue('copy', delta, dropped)
    counter = overflow_count.cols(flags.counter_index('contact_overflow'))
    cx.ops.append(('compact_add_int32', counter.ref(), counter.ref(), delta.ref()))
    cx.instructions['GpSimd'] += 1
    cx.issue('or_mask', delta, flag_word, 1 << flags.bit('CONTACT_OVERFLOW'))
    cx.issue('copy_if', flag_word, delta, dropped)
    cx.release(delta)


def emit(cx, valid, records, first_slot, capacity, dim, slots, ncon, flag_word, overflow_count):
    """Update borrowed slot fields and diagnostics in place. No answer map is an input.

    valid is a column of 0/1 bits in original row order. Both dictionaries have
    one row per record/slot and flattened component columns, including efc_address.
    Inputs must not alias outputs. Only [first_slot:first_slot+capacity] is replaced.
    """
    rows, slot_count = valid.shape[0], slots['cand'].shape[0]
    if (valid.shape != (rows, 1) or min(first_slot, capacity) < 0 or first_slot + capacity > slot_count or
            any(records[key].shape != (rows, width) or slots[key].shape != (slot_count, width)
                for key, width in _WIDTH.items())):
        raise ValueError('invalid packed contact or target slot layout')

    if rows:
        available, best = cx.temp(rows, 1), cx.temp(1, 1)
        cx.issue('fill', best, best, dim)
        reverse._op(cx, 'reverse_equal', available, records['dim'], best)
        cx.issue('mul', available, available, valid)
        if capacity:
            indices, retained = _select(cx, available, records['dist'], capacity, best)
        _sum(cx, best, available)
        cx.release(available)
        _overflow(cx, best, flag_word, overflow_count)
        cx.release(best)

    empty = dict(cand=-1, dim=dim, dist=CONTACT_INACTIVE_DIST, pos=0, frame=0, includemargin=0, efc_address=-1)
    if capacity:
        for key, fill in empty.items():
            target = slots[key].rows(first_slot, capacity)
            cx.issue('fill', target, target, fill)
    if rows and capacity:
        winners = gather.emit(cx, retained, indices, *(records[key] for key in _WIDTH))
        for key, winner in zip(_WIDTH, winners, strict=True):
            target = slots[key].rows(first_slot, capacity)
            cx.ops.append(('import_write', target.ref(), winner.ref(), retained.ref()))
            cx.instructions['Vector'] += 1
            cx.release(winner)
        cx.release(indices)
        cx.release(retained)
    if slot_count:
        active = cx.temp(slot_count, 1)
        cx.issue('ge', active, slots['cand'], 0)
        _sum(cx, ncon, active)
        cx.release(active)
    else:
        cx.issue('fill', ncon, ncon, 0)
