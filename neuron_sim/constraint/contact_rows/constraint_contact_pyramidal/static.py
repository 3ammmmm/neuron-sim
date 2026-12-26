"""Shared row and candidate indices for pyramidal contacts."""

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Binding, ConstraintType

STAGES = ('mj_kinematics', 'mj_comPos', 'mj_collision')
_ROWS = ('efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_active', 'efc_pos_imp',
         'efc_invweight', 'efc_solref', 'efc_solimp')
BINDING = Binding('constraint_contact_pyramidal',
                  ('contact_dist', 'contact_pos', 'contact_frame', 'contact_geom', 'contact_cand',
                   'contact_includemargin', 'contact_friction', 'contact_solref', 'contact_solimp',
                   'cdof', 'subtree_com', *_ROWS), _ROWS)


def _build(m):
    layout = make_constraint_layout(m)
    if not np.any(layout.efc_type == ConstraintType.CONTACT_PYRAMIDAL):
        return ()
    dims = make_contact_layout(m).contact_dim
    params = make_contact_params(m)
    groups = []
    for dim in np.unique(dims[dims > 1]):
        if dim not in (3, 4, 6):
            raise NotImplementedError(f'pyramidal contact dimension {dim}')
        slots = np.flatnonzero(dims == dim)
        candidates = np.flatnonzero(params.dim == dim)
        rows = layout.contact_efc_address[slots, None] + np.arange(2 * (dim - 1))
        geoms = params.geom[candidates]
        bodies = m.geom_bodyid[geoms]
        weight = m.body_invweight0[bodies, 0].sum(axis=1)
        for array in (slots, candidates, rows, geoms, bodies, weight):
            array.flags.writeable = False
        groups.append((dim, slots, candidates, rows, geoms, bodies, weight))
    return tuple(groups)


def tables(m):
    return m.cache(('constraint_contact_pyramidal', 'tables'), lambda: _build(m))
