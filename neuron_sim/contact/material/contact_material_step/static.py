"""Current-frame material ports and candidate-to-explicit-pair identity."""

import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.types import Binding

STAGES = ('mj_fwdPosition', 'mj_comVel')
PARAMS = ('contact_dim', 'contact_includemargin', 'contact_friction', 'contact_solref',
          'contact_solreffriction', 'contact_solimp')
BINDING = Binding(
    'contact_material_step',
    ('contact_cand', 'contact_geom', 'contact_dist', 'contact_pos', 'contact_frame', *PARAMS,
     'cvel', 'subtree_com', 'geom_material', 'pair_override', 'enabled'),
    ('contact_cand', 'contact_geom', 'pair_id', 'active', *PARAMS, 'restitution', 'threshold',
     'normal_velocity', 'restitution_target'),
)


def candidate_pairs(model):
    def build():
        layout = make_contact_layout(model)
        pairs = np.empty(layout.ncand, np.int32)
        for entries in layout.candidates.values():
            for pair, start, width in entries:
                pairs[start:start + width] = pair
        pairs.flags.writeable = False
        return pairs

    return model.cache(('contact_material_step', 'pairs'), build)
