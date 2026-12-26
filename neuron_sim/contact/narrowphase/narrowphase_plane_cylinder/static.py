"""Static pair geometry and detection margins for plane–cylinder collision."""

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Binding, EnableBit

_CAND = ('cand_dist', 'cand_pos', 'cand_frame')
BINDING = Binding(
    'narrowphase_plane_cylinder',
    ('geom_xpos', 'geom_xmat', *_CAND, 'pair_hit', 'flags', 'overflow_count'),
    (*_CAND, 'contact_dist', 'contact_pos', 'contact_frame', 'contact_cand', 'contact_geom', 'contact_dim',
     'contact_includemargin', 'contact_friction', 'contact_solref', 'contact_solreffriction', 'contact_solimp',
     'ncon', 'flags', 'overflow_count'),
)


def _build(model):
    layout = make_contact_layout(model)
    for family in layout.families:
        if family.name == 'plane_cylinder':
            if model.opt.enableflags & EnableBit.SPECULATIVE:
                raise NotImplementedError('plane_cylinder: speculative collision detection')
            plane, cylinder = layout.pair_geom[family.pairs].T
            size = model.geom_size[cylinder]
            params = make_contact_params(model)
            first = slice(family.slots.start, family.slots.stop, 4)
            margin = params.margin[first] + params.gap[first]
            size.flags.writeable = margin.flags.writeable = False
            return family.slots, plane, cylinder, size, margin, params.includemargin[first]
    return None


def tables(model):
    return model.cache((BINDING.segment, 'tables'), lambda: _build(model))
