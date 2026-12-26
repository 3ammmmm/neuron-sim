"""Write one contact candidate per sphere–cylinder pair."""

import numpy as np

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.narrowphase.narrowphase_sphere_cylinder.static import BINDING, tables
from neuron_sim.contact.narrowphase.sphere_cylinder_contacts.reference import contacts

__all__ = ['BINDING', 'candidates', 'run']


def run(m, d):
    model = m.cast(d.dtype)
    table = tables(model)
    if table is None:
        return d
    start, pairs, margins, gaps = table
    cand_dist, cand_pos, cand_frame = d.cand_dist.copy(), d.cand_pos.copy(), d.cand_frame.copy()
    for slot, (pair, margin, gap) in enumerate(zip(pairs, margins, gaps, strict=True), start):
        valid, dist, pos, frame = contacts(d.geom_xpos[:, pair], d.geom_xmat[:, pair], model.geom_size[pair],
                                           margin, gap)
        cand_dist[:, slot] = np.where(valid, dist, CONTACT_INACTIVE_DIST)
        cand_pos[:, slot] = np.where(valid[:, None], pos, 0)
        cand_frame[:, slot] = np.where(valid[:, None, None], frame, 0)
    return d.replace(cand_dist=cand_dist, cand_pos=cand_pos, cand_frame=cand_frame)


candidates = run
