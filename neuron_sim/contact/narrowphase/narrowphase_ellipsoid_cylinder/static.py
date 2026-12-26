"""Candidate-only contract for zero-margin ellipsoid–cylinder pairs."""

import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Binding

STAGES = ('mj_kinematics',)
_CAND = ('cand_dist', 'cand_pos', 'cand_frame')
BINDING = Binding('narrowphase_ellipsoid_cylinder', ('geom_xpos', 'geom_xmat', *_CAND), _CAND)


def tables(model):
    layout = make_contact_layout(model)
    for family in layout.families:
        if family.name == 'ellipsoid_cylinder':
            params = make_contact_params(model)
            if np.any(params.margin[family.slots]) or np.any(params.gap[family.slots]):
                raise NotImplementedError('ellipsoid_cylinder requires zero margin and gap')
            return family.slots.start, layout.pair_geom[family.pairs]
    return None
