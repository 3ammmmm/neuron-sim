"""Exchange packed C contact identities for one uncapped heightfield–capsule pair."""

import numpy as np

from neuron_sim.contact.hfield.hfield_capsule_pair_slots import pair_slots
from neuron_sim.contact.slots.multirecord_slot_map import _points
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST


def _partners(cost):
    """Minimum-cost row per column via shortest augmenting paths (at most 50 contacts)."""
    count = len(cost)
    row_price = np.zeros(count + 1, dtype=cost.dtype)
    col_price = np.zeros_like(row_price)
    owner = np.zeros(count + 1, dtype=np.intp)
    parent = np.zeros_like(owner)
    for row in range(1, count + 1):
        owner[0] = row
        col = 0
        slack = np.full(count, np.inf, dtype=cost.dtype)
        used = np.zeros(count + 1, dtype=bool)
        while owner[col]:
            used[col] = True
            current = owner[col]
            reduced = cost[current - 1] - row_price[current] - col_price[1:]
            better = ~used[1:] & (reduced < slack)
            slack[better] = reduced[better]
            parent[1:][better] = col
            next_col = np.argmin(np.where(used[1:], np.inf, slack)) + 1
            step = slack[next_col - 1]
            row_price[owner[used]] += step
            col_price[used] -= step
            slack[~used[1:]] -= step
            col = next_col
        while col:
            owner[col] = owner[parent[col]]
            col = parent[col]
    return owner[1:] - 1


def hfield_capsule_exchange(hfield, hfield_pos, hfield_mat, capsule_pos, capsule_mat, capsule_size, geom,
                            intervals, nslot, contacts, margin=0, ccd_iterations=35, ccd_tolerance=1e-6):
    """Return int32 (record_to_slot, slot_to_record), with -1 for holes, other pairs and padding.

    intervals[prism] = (absolute slot, width) in the caller's uncapped slot space.
    contacts[env] supplies geom, dist, pos and frame for actual C rows (not padded).
    Map collision records, independently of whether they produce constraint rows.
    """
    nenv = len(hfield_pos)
    if len(contacts) != nenv:
        raise ValueError('expected one packed C contact list per environment')
    shape = (nenv, nslot)
    dtype = hfield_pos.dtype
    buffers = pair_slots(hfield, hfield_pos, hfield_mat, capsule_pos, capsule_mat, capsule_size, geom, intervals,
                         np.full(shape, CONTACT_INACTIVE_DIST, dtype), np.zeros((*shape, 3), dtype),
                         np.zeros((*shape, 3, 3), dtype), margin, ccd_iterations, ccd_tolerance)
    capacity = max((len(records['geom']) for records in contacts), default=0)
    to_slot = np.full((nenv, capacity), -1, np.int32)
    to_record = np.full(shape, -1, np.int32)
    for env, records in enumerate(contacts):
        rows = np.flatnonzero((records['geom'] == geom).all(axis=1))
        candidates = {name.removeprefix('cand_'): value[env] for name, value in buffers.items()}
        slots = np.flatnonzero(candidates['dist'] != CONTACT_INACTIVE_DIST)
        if len(rows) != len(slots):
            raise ValueError(f'environment {env}: {len(rows)} C records for {len(slots)} retained prisms')
        if len(rows):
            delta = _points(candidates, slots)[:, None] - _points(records, rows).astype(dtype)
            cost = np.linalg.norm(delta, axis=-1)
            if not np.isfinite(cost).all():
                raise ValueError('nonfinite contact mismatch')
            matched = slots[_partners(cost)]
            to_slot[env, rows] = matched
            to_record[env, matched] = rows
    return to_slot, to_record
