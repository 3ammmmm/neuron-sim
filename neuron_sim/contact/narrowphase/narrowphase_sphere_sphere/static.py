"""Model-only pair indices and candidate slots shared by both devices."""

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.types import Binding

STAGES = ('mj_kinematics',)

BINDING = Binding('narrowphase_sphere_sphere',
                  ('geom_xpos', 'geom_xmat', 'cand_dist', 'cand_pos', 'cand_frame', 'pair_hit',
                   'flags', 'overflow_count'),
                  ('cand_dist', 'cand_pos', 'cand_frame', 'contact_dist', 'contact_pos', 'contact_frame',
                   'contact_geom', 'contact_dim', 'contact_includemargin', 'contact_friction', 'contact_solref',
                   'contact_solreffriction', 'contact_solimp', 'contact_cand', 'ncon', 'flags', 'overflow_count'))


def _build(model):
    layout = make_contact_layout(model)
    for family in layout.families:
        if family.name == 'sphere_sphere':
            return family, layout.pair_geom[family.pairs].T
    return None


def tables(model):
    return model.cache(('narrowphase_sphere_sphere', 'tables'), lambda: _build(model))
