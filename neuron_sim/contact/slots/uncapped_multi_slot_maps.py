"""Assign packed records to fixed slots in one uncapped condim group."""

from collections import defaultdict

import nki.language as nl

from neuron_sim.contact.slots.contact_pair_record_slots import _distance
from neuron_sim.contact.slots.sensor_contact_match.kernel import _slot_row
from neuron_sim.contact.slots.sensor_contact_match.kernel import execute_ops as execute_ops
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="uncapped_multi_slot_maps",
    summary="Build the record-to-slot and slot-to-record maps of one uncapped condim group by nearest position.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
    pattern="emitter",
)


def _constant(cx, value, dtype=nl.int32):
    tile = cx.temp(1, 1, dtype)
    cx.issue('fill', tile, tile, value)
    return tile


def _matches(cx, geom, pair, active):
    first, second = pair
    normal, reverse = (_slot_row(cx, geom.cols(0), endpoint) for endpoint in pair)
    for mask, endpoint in ((normal, second), (reverse, first)):
        other = _slot_row(cx, geom.cols(1), endpoint)
        cx.issue('mul', mask, mask, other)
        cx.release(other)
    cx.issue('copy_if', normal, reverse, reverse)
    cx.issue('mul', normal, normal, active)
    cx.release(reverse)
    return normal


def _assign(cx, entries, matches, candidates, valid, points, forward, inverse):
    """DP over subsets of this pair only; trace the active subset back to C rows."""
    records = points.shape[0]
    states = 1 << len(entries)
    costs = cx.temp(1, states)
    cx.issue('fill', costs, costs, float('inf'))
    cx.issue('fill', costs.cols(0), costs.cols(0), 0)
    choices = cx.temp(records, states, nl.int32)
    cx.issue('fill', choices, choices, 0)
    bits = [_constant(cx, 1 << index) for index in range(len(entries))]
    for row in range(records):
        edges = []
        for candidate, _ in entries:
            distance = _distance(cx, candidates.rows(candidate, 1), points.rows(row, 1))
            edges.append(cx.select(matches.cols(row), distance, float('inf')))
            cx.release(distance)
        for state in reversed(range(1, states)):
            best = costs.cols(state)
            for index in reversed(range(len(entries))):
                bit = 1 << index
                if state & bit:
                    trial = cx.binary('add', costs.cols(state ^ bit), edges[index])
                    take = cx.binary('greater', best, trial)
                    cx.issue('copy_if', best, trial, take)
                    cx.issue('copy_if', choices.rows(row, 1).cols(state), bits[index], take)
                    cx.release(trial)
                    cx.release(take)
        for edge in edges:
            cx.release(edge)
    cx.release(costs)

    state = _constant(cx, 0)
    for (candidate, _), bit in zip(entries, bits, strict=True):
        active_bit = cx.binary('mul', valid.rows(candidate, 1), bit)
        cx.issue('add', state, state, active_bit)
        cx.release(active_bit)
        cx.release(bit)
    for row in reversed(range(records)):
        bit = _constant(cx, 0)
        for subset in range(1, states):
            selected = _slot_row(cx, state, subset)
            cx.issue('copy_if', bit, choices.rows(row, 1).cols(subset), selected)
            cx.release(selected)
        ordinal = _constant(cx, row)
        for index, (_, slot) in enumerate(entries):
            selected = _slot_row(cx, bit, 1 << index)
            target = _constant(cx, slot)
            cx.issue('copy_if', forward.cols(row), target, selected)
            cx.issue('copy_if', inverse.cols(slot), ordinal, selected)
            cx.release(target)
            cx.release(selected)
        cx.issue('sub', state, state, bit)
        cx.release(ordinal)
        cx.release(bit)
    cx.release(state)
    cx.release(choices)


def emit(cx, layout, dim, candidates, candidate_active, points, geom, contact_dim, contact_active):
    """Borrow row tiles; return owned int32 [1,R] and [1,ncon_max], holes = -1.

    Float32 point columns are pos(3), dist(1), frame(9) in both lists. Masks
    are int32 0/1. Active counts per geometry pair must agree, as in multirecord_slot_map.
    Candidate indices are global; contact indices retain the input row order.
    """
    records = points.shape[0]
    for tile, rows, width, dtype in (
        (candidates, layout.ncand, 13, nl.float32), (candidate_active, layout.ncand, 1, nl.int32),
        (points, records, 13, nl.float32), (geom, records, 2, nl.int32),
        (contact_dim, records, 1, nl.int32), (contact_active, records, 1, nl.int32),
    ):
        if tile.shape != (rows, width) or cx.dtypes[tile.slot] != dtype:
            raise ValueError(f'expected {dtype} [{rows},{width}]')
    group = sorted((candidate, (int(left), int(right)))
                   for (left, right, group_dim), ranges in layout.candidates.items() if group_dim == dim
                   for _, start, width in ranges for candidate in range(start, start + width))
    slots = [slot for slot, group_dim in enumerate(layout.contact_dim) if group_dim == dim]
    if len(slots) != len(group):
        raise ValueError('expected an uncapped condim group')
    pairs = defaultdict(list)
    for (candidate, pair), slot in zip(group, slots, strict=True):
        pairs[pair].append((candidate, slot))
    forward = cx.temp(1, records, nl.int32)
    inverse = cx.temp(1, layout.ncon_max, nl.int32)
    for table in (forward, inverse):
        if table.shape[1]:
            cx.issue('fill', table, table, -1)
    if not records or not pairs:
        return forward, inverse
    active = _slot_row(cx, contact_dim, int(dim))
    present = _slot_row(cx, contact_active)
    cx.issue('mul', active, active, present)
    cx.release(present)
    for pair, entries in pairs.items():
        matches = _matches(cx, geom, pair, active)
        if len(entries) == 1:
            candidate, slot = entries[0]
            target = _constant(cx, slot)
            for row in range(records):
                take = cx.binary('mul', matches.cols(row), candidate_active.rows(candidate, 1))
                ordinal = _constant(cx, row)
                cx.issue('copy_if', forward.cols(row), target, take)
                cx.issue('copy_if', inverse.cols(slot), ordinal, take)
                cx.release(ordinal)
                cx.release(take)
            cx.release(target)
        else:
            _assign(cx, entries, matches, candidates, candidate_active, points, forward, inverse)
        cx.release(matches)
    cx.release(active)
    return forward, inverse
