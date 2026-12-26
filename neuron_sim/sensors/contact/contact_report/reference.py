"""Query solved fixed-slot contact and constraint fields without changing the frame."""

import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sensors.contact.contact_report.static import BINDING as BINDING
from neuron_sim.sensors.contact.contact_report.static import ContactReport, outputs, query
from neuron_sim.contact.core.contact_force import contact_force


def run(model, data, *, geom_ids=None, capacity=None):
    ids, limit = query(model, geom_ids, capacity)
    report = ContactReport(**{name: np.zeros((data.nenv, *shape), dtype)
                              for name, (shape, dtype) in outputs(limit, ids, data.dtype).items()})
    report.slot.fill(-1)
    report.geom.fill(-1)
    report.assembly_overflow[:] = data.overflow_count[:, flags.counter_index('contact_overflow')]
    present = (data.contact_cand >= 0) & (data.contact_geom >= 0).all(axis=2)
    report.total_count[:] = present.sum(axis=1)
    report.count[:] = np.minimum(report.total_count, limit)
    report.overflow[:] = report.total_count - report.count
    dest = np.nonzero(np.arange(limit) < report.count[:, None])
    if not len(dest[0]):
        return report
    env = dest[0]
    if limit < present.shape[1]:
        depth = np.where(present, data.contact_dist, np.inf)
        slot = np.argsort(depth, axis=1, kind='stable')[dest]
    else:
        slot = np.nonzero(present)[1]
    report.slot[dest] = slot
    report.geom[dest] = data.contact_geom[env, slot]
    report.pos[dest] = data.contact_pos[env, slot]
    frame = data.contact_frame[env, slot]
    report.normal[dest] = frame[:, 0]
    local = contact_force(model, data)[env, slot, :3]
    starts = make_constraint_layout(model).contact_efc_address[slot]
    live = starts >= 0
    live[live] = data.efc_active[env[live], starts[live]]
    local[live, 0] -= data.contact_adhesion[env[live], slot[live]]
    report.force[dest] = np.einsum('ni,nij->nj', local, frame)
    for column, geom in enumerate(ids):
        side = (report.geom[..., 1] == geom).astype(data.dtype) - (report.geom[..., 0] == geom)
        report.net_force[:, column] = (side[..., None] * report.force).sum(axis=1)
    return report
