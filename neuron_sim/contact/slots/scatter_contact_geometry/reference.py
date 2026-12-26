"""Write current-frame C contact geometry into selected fixed slots."""

import numpy as np

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST


def scatter_contact_geometry(data, contacts, slot_to_record):
    """Return updated Data using the slot-to-original-C-row table of contact_group_slot_map.

    contacts contains one dict of geom, dist, pos and frame arrays per environment.
    The target layout supplies candidate IDs at mapped slots and geometry IDs at
    empty slots. A -1 map entry retires the slot regardless of its old contents.
    """
    active = slot_to_record >= 0
    if active.shape != data.contact_cand.shape or len(contacts) != len(active):
        raise ValueError('contact batch or slot layout shape mismatch')
    if np.any(data.contact_cand[active] < 0):
        raise ValueError('mapped slot has no target candidate')

    geom = data.contact_geom.copy()
    dist = np.full_like(data.contact_dist, CONTACT_INACTIVE_DIST)
    pos = np.zeros_like(data.contact_pos)
    frame = np.zeros_like(data.contact_frame)
    for env, records in enumerate(contacts):
        slots = np.flatnonzero(active[env])
        rows = slot_to_record[env, slots]
        geom[env, slots] = records['geom'][rows]
        dist[env, slots] = records['dist'][rows]
        pos[env, slots] = records['pos'][rows]
        frame[env, slots] = records['frame'][rows].reshape(-1, 3, 3)
    return data.replace(contact_geom=geom, contact_dist=dist, contact_pos=pos, contact_frame=frame,
                        contact_cand=np.where(active, data.contact_cand, -1), ncon=active.sum(1, dtype=data.ncon.dtype))
