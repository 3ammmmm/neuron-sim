"""Model-only indices, capsule sizes and inactive second-slot distances."""

import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Binding

STAGES = ("mj_kinematics",)
_CAND = ('cand_dist', 'cand_pos', 'cand_frame')
BINDING = Binding('narrowphase_capsule_capsule',
                  ('geom_xpos', 'geom_xmat', *_CAND, 'pair_hit', 'flags', 'overflow_count'),
                  (*_CAND, 'contact_dist', 'contact_pos', 'contact_frame', 'contact_geom', 'contact_dim',
                   'contact_includemargin', 'contact_friction', 'contact_solref', 'contact_solreffriction',
                   'contact_solimp', 'contact_cand', 'ncon', 'flags', 'overflow_count'))


def _build(model):
    layout = make_contact_layout(model)
    for family in layout.families:
        if family.name == 'capsule_capsule':
            first, second = layout.pair_geom[family.pairs].T
            margin = make_contact_params(model).includemargin[family.slots][1::2]
            inactive = np.maximum(1, margin.astype(model.dtype, copy=False))
            size1, size2 = model.geom_size[first], model.geom_size[second]
            inactive.flags.writeable = size1.flags.writeable = size2.flags.writeable = False
            return family.slots, first, second, size1, size2, inactive
    return None


def tables(model):
    return model.cache((BINDING.segment, 'tables'), lambda: _build(model))
