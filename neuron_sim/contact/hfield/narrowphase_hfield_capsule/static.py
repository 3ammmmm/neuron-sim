"""Static height-field windows and capsule detection margins."""

from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.runtime.layout_contact import hfield_window, make_contact_layout
from neuron_sim.types import Binding

STAGES = ('mj_kinematics',)
_CAND = ('cand_dist', 'cand_pos', 'cand_frame')
BINDING = Binding(
    'narrowphase_hfield_capsule',
    ('geom_xpos', 'geom_xmat', *_CAND, 'pair_hit', 'flags', 'overflow_count'),
    (*_CAND, 'contact_dist', 'contact_pos', 'contact_frame', 'contact_geom', 'contact_dim',
     'contact_includemargin', 'contact_friction', 'contact_solref', 'contact_solreffriction', 'contact_solimp',
     'contact_cand', 'ncon', 'flags', 'overflow_count'),
)


def _build(model):
    layout = make_contact_layout(model)
    family = next((entry for entry in layout.families if entry.name == 'hfield_capsule'), None)
    if family is None:
        return None
    params = make_contact_params(model)
    hfields = make_convex(model).hfields
    intervals, rows = [], []
    start = family.slots.start
    for pair in range(family.pairs.start, family.pairs.stop):
        hill, capsule = layout.pair_geom[pair]
        window = hfield_window(model, hill, capsule, layout.pair_id[pair])
        width = 2 * window[0] * window[1]
        intervals.append((start, width))
        rows.append((hill, capsule, hfields[model.geom_dataid[hill]], model.geom_size[capsule],
                     params.margin[start] + params.gap[start], window))
        start += width
    return layout.ncand, tuple(intervals), tuple(rows)


def tables(model):
    return model.cache((BINDING.segment, 'tables'), lambda: _build(model))
