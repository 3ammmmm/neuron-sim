"""Assemble piece witnesses, dropping duplicates on the seams between pieces of one source geom."""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.cone_geometry.static import dispatch
from neuron_sim.contact.convex_ccd.narrowphase_cone import reference as narrowphase_cone
from neuron_sim.contact.core.nonconvex_mesh.static import BINDING as BINDING
from neuron_sim.contact.core.nonconvex_mesh.static import SEAM, contact_table
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.contact.core.broadphase import reference as broadphase


def compact(model, data):
    """Contact slots with seam duplicates dropped; ``contact_geom`` keeps the model (piece) geom ids."""
    layout = make_contact_layout(model)
    params, sources, comparisons = contact_table(model)
    valid = data.cand_dist < params.includemargin
    valid[:, sources[:, 0] == sources[:, 1]] = False
    for (first, pair), (second, _) in comparisons:
        same = valid[:, first] & data.pair_hit[:, pair].astype(bool)
        for values in (data.cand_pos, data.cand_frame[:, :, 0], data.cand_dist[..., None]):
            same &= np.abs(values[:, first] - values[:, second]).sum(axis=1) < SEAM
        valid[:, second] &= ~same
    return _contact_compact.compact(model, data, validity=((np.arange(layout.ncand), valid),))


def run(m, d):
    model = m.cast(d.dtype)
    layout = make_contact_layout(model)
    if not layout.ncand:
        return d
    data = broadphase.run(model, d)
    ordinary, cones = dispatch(model)
    for family in layout.families:
        if ordinary is not None and family.name not in ordinary:
            continue
        stage = ops.locate(f'narrowphase_{family.name}', 'reference')
        data = stage.candidates(model, data)
    if cones:
        data = narrowphase_cone.candidates(model, data)
    return compact(model, data)
