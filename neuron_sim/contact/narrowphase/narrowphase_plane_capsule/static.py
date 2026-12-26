"""Static candidate slots and geometry for plane–capsule collision."""

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.types import Binding, EnableBit

_CANDIDATES = ('cand_dist', 'cand_pos', 'cand_frame')
STAGES = ('mj_kinematics',)
BINDING = Binding(
    'narrowphase_plane_capsule',
    ('geom_xpos', 'geom_xmat', *_CANDIDATES, 'pair_hit', 'flags', 'overflow_count'),
    (*_CANDIDATES, 'contact_dist', 'contact_pos', 'contact_frame', 'contact_geom', 'contact_dim',
     'contact_includemargin', 'contact_friction', 'contact_solref', 'contact_solreffriction', 'contact_solimp',
     'contact_cand', 'ncon', 'flags', 'overflow_count'),
)


def _build(model):
    layout = make_contact_layout(model)
    for family in layout.families:
        if family.name == 'plane_capsule':
            if model.opt.enableflags & EnableBit.SPECULATIVE:
                raise NotImplementedError('plane_capsule: speculative collision detection')
            planes, capsules = layout.pair_geom[family.pairs].T
            sizes = model.geom_size[capsules, :2]
            sizes.flags.writeable = False
            return family, planes, capsules, sizes
    return None


def tables(model):
    return model.cache(('narrowphase_plane_capsule', 'tables'), lambda: _build(model))
