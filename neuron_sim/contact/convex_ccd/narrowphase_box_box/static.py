"""Shared model inputs and binding for box–box contacts."""

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Binding, EnableBit

STAGES = ('mj_kinematics',)
_CAND = ('cand_dist', 'cand_pos', 'cand_frame')
BINDING = Binding('narrowphase_box_box',
                  ('geom_xpos', 'geom_xmat', *_CAND, 'pair_hit', 'flags', 'overflow_count'),
                  (*_CAND, 'contact_dist', 'contact_pos', 'contact_frame', 'contact_geom', 'contact_dim',
                   'contact_includemargin', 'contact_friction', 'contact_solref', 'contact_solreffriction',
                   'contact_solimp', 'contact_cand', 'ncon', 'flags', 'overflow_count'))


def _build(model):
    layout = make_contact_layout(model)
    for family in layout.families:
        if family.name == 'box_box':
            if model.opt.enableflags & EnableBit.SPECULATIVE:
                raise NotImplementedError('box_box: speculative collision detection')
            params = make_contact_params(model)
            pairs = layout.pair_geom[family.pairs]
            width = (family.slots.stop - family.slots.start) // len(pairs)
            return tuple((slice(start, start + width), first, second, model.geom_size[first], model.geom_size[second],
                          params.margin[start] + params.gap[start], params.includemargin[start])
                         for (first, second), start in zip(pairs, range(family.slots.start, family.slots.stop, width),
                                                           strict=True))
    return None


def tables(model):
    return model.cache((BINDING.segment, 'tables'), lambda: _build(model))
