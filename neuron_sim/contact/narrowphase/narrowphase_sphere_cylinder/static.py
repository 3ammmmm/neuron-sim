"""Candidate-only binding for the sphere–cylinder family."""

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Binding

STAGES = ('mj_kinematics',)
_CAND = ('cand_dist', 'cand_pos', 'cand_frame')
BINDING = Binding('narrowphase_sphere_cylinder', ('geom_xpos', 'geom_xmat', *_CAND), _CAND)


def tables(model):
    layout = make_contact_layout(model)
    for family in layout.families:
        if family.name == 'sphere_cylinder':
            params = make_contact_params(model)
            slots = family.slots
            return slots.start, layout.pair_geom[family.pairs], params.margin[slots], params.gap[slots]
    return None
