"""Model-only inputs for plane–ellipsoid collision."""

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.types import Binding, EnableBit

STAGES = ('mj_kinematics', 'mj_collision')

_CAND = ('cand_dist', 'cand_pos', 'cand_frame')
BINDING = Binding(
    'narrowphase_plane_ellipsoid',
    ('geom_xpos', 'geom_xmat', *_CAND, 'pair_hit', 'flags', 'overflow_count'),
    (*_CAND, 'contact_dist', 'contact_pos', 'contact_frame', 'contact_cand', 'contact_geom', 'contact_dim',
     'contact_includemargin', 'contact_friction', 'contact_solref', 'contact_solreffriction', 'contact_solimp',
     'ncon', 'flags', 'overflow_count'),
)


def _build(model):
    layout = make_contact_layout(model)
    for family in layout.families:
        if family.name == 'plane_ellipsoid':
            if model.opt.enableflags & EnableBit.SPECULATIVE:
                raise NotImplementedError('plane_ellipsoid: speculative collision detection')
            plane, ellipsoid = layout.pair_geom[family.pairs].T
            size = model.geom_size[ellipsoid]
            size.flags.writeable = False
            return family.slots, plane, ellipsoid, size
    return None


def tables(model):
    return model.cache((BINDING.segment, 'tables'), lambda: _build(model))
