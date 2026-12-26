"""Resolve already-compacted contact slots against one environment's dense records."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="capped_slot_source",
    summary="Find the original C contact row behind each compacted slot of one condim group.",
    reference=("capped_slot_source",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def capped_slot_source(data, env, slots, contact):
    """Return original C row numbers in group-slot order, or -1 for empty slots.

    `slots` indexes one condim group; `contact` exposes the same frame's
    unfiltered geom, dim, pos, dist and frame arrays in original row order.
    """
    slots = np.asarray(slots, dtype=np.intp)
    source = np.full(slots.shape, -1, dtype=np.intp)
    rows_by_pair = {}
    for row, (geom, dim) in enumerate(zip(contact.geom, contact.dim, strict=True)):
        rows_by_pair.setdefault((*geom, dim), []).append(row)

    for offset in np.flatnonzero(data.contact_cand[env, slots] >= 0):
        slot = slots[offset]
        key = (*data.contact_geom[env, slot], data.contact_dim[env, slot])
        rows = rows_by_pair.get(key)
        if not rows:
            raise ValueError(f'no unclaimed C contact for slot {slot}, geom/condim {key}')
        if len(rows) == 1:
            source[offset] = rows.pop()
            continue
        dtype = data.contact_pos.dtype
        pos = contact.pos[rows].astype(dtype, copy=False) - data.contact_pos[env, slot]
        depth = contact.dist[rows].astype(dtype, copy=False) - data.contact_dist[env, slot]
        frame = contact.frame[rows].reshape(-1, 3, 3).astype(dtype, copy=False) - data.contact_frame[env, slot]
        order = np.lexsort((np.max(np.abs(frame), axis=(1, 2)), np.abs(depth), np.max(np.abs(pos), axis=1)))
        source[offset] = rows.pop(order[0])
    return source
