"""Recover compact C row identities from current height-field prism candidates."""

import numpy as np


def hfield_convex_exchange(layout, dim, buffers, contacts):
    """Return (row -> fixed slot, fixed slot -> row), padded per environment with -1.

    buffers is the shared zero-margin candidate table. contacts contains one
    compact record dictionary per environment. Within each geom pair C
    emits hits in (row, column, triangle) order, even when the witness is tied.
    Keep that order; rows from distinct geom pairs may be interleaved.
    """
    dist = buffers['cand_dist']
    if dist.shape != (len(contacts), layout.ncand):
        raise ValueError('expected one full candidate table per environment')
    intervals = sorted((start, width, pair, key[:2]) for key, entries in layout.candidates.items() if key[2] == dim
                       for pair, start, width in entries)
    group = np.flatnonzero(layout.contact_dim == dim)
    if len(group) != sum(width for _, width, _, _ in intervals):
        raise ValueError(f'condim {dim} is not uncapped')

    capacity = max((len(records['dim']) for records in contacts), default=0)
    to_slot = np.full((len(contacts), capacity), -1, dtype=np.int32)
    to_row = np.full((len(contacts), layout.ncon_max), -1, dtype=np.int32)
    offset = 0
    by_pair = {}
    for start, width, pair, geoms in intervals:
        if layout.families[layout.pair_family[pair]].name == 'hfield_convex':
            interval = slice(start, start + width)
            by_pair.setdefault(geoms, []).append((interval, group[offset:offset + width]))
        offset += width
    for env, records in enumerate(contacts):
        packed = {}
        for row in np.flatnonzero(records['active'] & (records['dim'] == dim)):
            packed.setdefault(tuple(sorted(records['geom'][row])), []).append(row)
        for geoms, ranges in by_pair.items():
            rows = packed.get(geoms, [])
            hits = np.concatenate([slots[dist[env, interval] < 0] for interval, slots in ranges])
            if len(hits) != len(rows):
                raise ValueError(f'geometry pair {geoms}: {len(hits)} active candidates for {len(rows)} C records')
            to_slot[env, rows], to_row[env, hits] = hits, rows
    return to_slot, to_row
