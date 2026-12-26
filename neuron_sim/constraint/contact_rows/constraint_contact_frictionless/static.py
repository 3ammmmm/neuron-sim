"""Public contact slots and static body pairs for normal-only rows."""

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Binding, ConstraintType

STAGES = ('mj_kinematics', 'mj_comPos', 'mj_collision')
_ROWS = ('efc_J', 'efc_active', 'efc_pos', 'efc_pos_imp', 'efc_margin', 'efc_frictionloss',
         'efc_invweight', 'efc_solref', 'efc_solimp')
BINDING = Binding('constraint_contact_frictionless',
                  ('contact_cand', 'contact_geom', 'contact_pos', 'contact_frame', 'contact_dist',
                   'contact_includemargin', 'contact_solref', 'contact_solimp', 'cdof', 'subtree_com', *_ROWS), _ROWS)


def _build(model):
    layout = make_constraint_layout(model)
    rows = np.flatnonzero(layout.efc_type == ConstraintType.CONTACT_FRICTIONLESS)
    if not rows.size:
        return None
    slots = layout.efc_id[rows]
    contact = make_contact_layout(model)
    params = make_contact_params(model)
    candidates = contact.uncapped_candidates.get(1)
    if candidates is None:
        candidates = np.flatnonzero(params.dim == 1)
    geoms = params.geom[candidates]
    bodies = model.geom_bodyid[geoms]
    weight = model.body_invweight0[bodies, 0].sum(axis=1)
    weld = np.where(model.body_treeid[bodies] >= 0, model.body_weldid[bodies], 0)
    movable = weld[:, 0] != weld[:, 1]
    for array in (rows, slots, candidates, geoms, bodies, weight, movable):
        array.flags.writeable = False
    return rows, slots, candidates, geoms[:, 0], bodies, weight, movable


def tables(model):
    return model.cache((BINDING.segment, 'tables'), lambda: _build(model))
