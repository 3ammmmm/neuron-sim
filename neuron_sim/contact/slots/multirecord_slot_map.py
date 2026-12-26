"""Match one uncapped condim group without compacting its candidate positions."""

from collections import defaultdict
from functools import cache

import numpy as np

from neuron_sim.contact.slots.uncapped_contact_slots import slot_of_candidate
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="multirecord_slot_map",
    summary="Match the active candidates of one uncapped condim group to C contact records, both ways.",
    reference=("multirecord_slot_map",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def _points(records, indices):
    return np.column_stack([records[field][indices].reshape(len(indices), -1) for field in ('pos', 'dist', 'frame')])


def _assignment(costs):
    """Minimum total mismatch on a single small contact manifold."""
    @cache
    def solve(available):
        if not available:
            return 0., ()
        point = len(costs) - available.bit_count()
        choices = []
        for record, cost in enumerate(costs[point]):
            bit = 1 << record
            if available & bit:
                rest, order = solve(available ^ bit)
                choices.append((cost + rest, (record, *order)))
        return min(choices)

    return solve((1 << len(costs)) - 1)[1]


def multirecord_slot_map(layout, dim, candidates, contacts):
    """Return (C row -> fixed slot, fixed slot -> C row) for one environment.

    Both inputs supply dist, pos, frame and an active mask in their original index
    spaces; compact C records also supply geom and dim. Inactive entries and
    entries outside the requested group have no partner (-1).
    """
    group = sorted((candidate, key[:2]) for key, entries in layout.candidates.items() if key[2] == dim
                   for _, start, width in entries for candidate in range(start, start + width))
    if len(group) != np.count_nonzero(layout.contact_dim == dim):
        raise ValueError(f'condim {dim} is not uncapped')

    by_pair = defaultdict(list)
    for position, (candidate, pair) in enumerate(group):
        if candidates['active'][candidate]:
            by_pair[pair].append((candidate, slot_of_candidate(layout, dim, position)))
    rows_by_pair = defaultdict(list)
    for row in np.flatnonzero(contacts['active'] & (contacts['dim'] == dim)):
        rows_by_pair[tuple(sorted(contacts['geom'][row]))].append(row)

    to_slot = np.full(len(contacts['dim']), -1, dtype=np.int32)
    to_row = np.full(layout.ncon_max, -1, dtype=np.int32)
    for pair in by_pair.keys() | rows_by_pair.keys():
        entries, rows = by_pair[pair], rows_by_pair[pair]
        if len(entries) != len(rows):
            raise ValueError(f'geometry pair {pair}: {len(entries)} active candidates for {len(rows)} C records')
        indices, slots = zip(*entries, strict=True)
        delta = _points(candidates, list(indices))[:, None] - _points(contacts, rows)
        for slot, record in zip(slots, _assignment(np.linalg.norm(delta, axis=-1)), strict=True):
            row = rows[record]
            to_slot[row], to_row[slot] = slot, row
    return to_slot, to_row
