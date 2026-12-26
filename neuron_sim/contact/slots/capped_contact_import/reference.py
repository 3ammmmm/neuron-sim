# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_driver.py (MuJoCo 4.1.0).
# Changes: gather packed C rows.
"""Import one capped condim group without disturbing adjacent slot groups."""

import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST

_FIELDS = ('geom', 'cand', 'dim', 'dist', 'pos', 'frame', 'friction', 'solref', 'solreffriction', 'solimp',
           'includemargin')


def capped_contact_import(data, contacts, first_slot, capacity, dim, efc_address):
    """Return updated Data and slot addresses for this frame's capped group.

    contacts contains one dictionary of untruncated C-order arrays per env,
    augmented with the layout candidate ID (`cand`) of each source record.
    The destination group occupies [first_slot, first_slot + capacity). Other
    slots, including their supplied C row addresses, remain as passed in.
    """
    stop = first_slot + capacity
    if first_slot < 0 or capacity < 0 or stop > data.contact_cand.shape[1]:
        raise ValueError('capped group outside slot layout')
    if len(contacts) != data.nenv or efc_address.shape != data.contact_cand.shape:
        raise ValueError('contact batch or address layout mismatch')

    fields = {name: getattr(data, 'contact_' + name).copy() for name in _FIELDS}
    address = efc_address.copy()
    dropped = np.zeros_like(data.ncon)
    for env, records in enumerate(contacts):
        rows = np.flatnonzero(records['dim'] == dim)
        depth = records['dist'][rows].astype(data.dtype, copy=False)
        kept = rows[np.argsort(depth, kind='stable')[:capacity]]
        dropped[env] = rows.size - kept.size
        end = first_slot + kept.size
        for name, target in fields.items():
            values = records[name][kept]
            if name == 'frame':
                values = values.reshape(-1, 3, 3)
            target[env, first_slot:end] = values
        address[env, first_slot:end] = records['efc_address'][kept]
        address[env, end:stop] = -1
        for name, fill in (('cand', -1), ('dim', dim), ('dist', CONTACT_INACTIVE_DIST),
                           ('pos', 0), ('frame', 0), ('includemargin', 0)):
            fields[name][env, end:stop] = fill

    counts = data.overflow_count.copy()
    counts[:, flags.counter_index('contact_overflow')] += dropped
    mask = (dropped > 0).astype(data.flags.dtype) << flags.bit('CONTACT_OVERFLOW')
    updated = data.replace(**{'contact_' + name: value for name, value in fields.items()},
                           ncon=(fields['cand'] >= 0).sum(axis=1, dtype=data.ncon.dtype),
                           overflow_count=counts, flags=data.flags | mask)
    return updated, address
