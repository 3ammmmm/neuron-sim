"""Inline single-pair candidate lookup; lower the caller's stream with execute_ops."""

from collections import Counter

import nki.language as nl

from neuron_sim.contact.slots.sensor_contact_match.kernel import _slot_row
from neuron_sim.contact.slots.sensor_contact_match.kernel import execute_ops as execute_ops
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="single_pair_candidate_lookup",
    summary="Look up the uncapped candidate position of each contact record from its geometry pair and condim.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
    pattern="emitter",
)


def _entries(layout):
    capacity = Counter(layout.contact_dim)
    ranges = sorted((int(start), int(width), pair, key) for key, matches in layout.candidates.items()
                    for pair, start, width in matches)
    counts = Counter()
    for _, width, _, key in ranges:
        counts[key[2]] += width
    offsets = Counter()
    for _, width, pair, key in ranges:
        first, second, dim = key
        position = offsets[dim]
        offsets[dim] += width
        if (width == 1 and counts[dim] == capacity[dim] and len(layout.candidates[key]) == 1
                and not layout.families[layout.pair_family[pair]].name.startswith('hfield_')):
            yield int(first), int(second), int(dim), position


def emit(cx, layout, contact_geom, contact_dim):
    """Borrow int32 [R,2] and [R,1]; return owned int32 [1,R], -1 for unsupported identities."""
    records, width = contact_geom.shape
    if (width != 2 or contact_dim.shape != (records, 1)
            or any(cx.dtypes[tile.slot] != nl.int32 for tile in (contact_geom, contact_dim))):
        raise ValueError('expected int32 geometry pairs [R,2] and dimensions [R,1]')
    result = cx.temp(1, records, nl.int32)
    cx.issue('fill', result, result, -1)
    left, right = contact_geom.cols(0), contact_geom.cols(1)
    for first, second, dim, position in _entries(layout):
        forward = _slot_row(cx, left, first)
        reverse = _slot_row(cx, left, second)
        for mask, endpoint in ((forward, second), (reverse, first)):
            other = _slot_row(cx, right, endpoint)
            cx.issue('mul', mask, mask, other)
            cx.release(other)
        cx.issue('copy_if', forward, reverse, reverse)
        cx.release(reverse)
        group = _slot_row(cx, contact_dim, dim)
        cx.issue('mul', forward, forward, group)
        cx.release(group)
        value = cx.temp(1, records, nl.int32)
        cx.issue('fill', value, value, position)
        cx.issue('copy_if', result, value, forward)
        cx.release(value)
        cx.release(forward)
    return result
