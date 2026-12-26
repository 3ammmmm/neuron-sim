"""Static prism ranges and per-pair geometry for height field–sphere collision."""

from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.runtime.layout_contact import hfield_sphere_window, make_contact_layout
from neuron_sim.types import Binding

STAGES = ('mj_kinematics',)
_CAND = ('cand_dist', 'cand_pos', 'cand_frame')
BINDING = Binding(
    'narrowphase_hfield_sphere',
    ('geom_xpos', 'geom_xmat', *_CAND, 'pair_hit', 'flags', 'overflow_count'),
    (*_CAND, 'contact_dist', 'contact_pos', 'contact_frame', 'contact_geom', 'contact_dim',
     'contact_includemargin', 'contact_friction', 'contact_solref', 'contact_solreffriction', 'contact_solimp',
     'contact_cand', 'ncon', 'flags', 'overflow_count'),
)


def _build(model):
    layout = make_contact_layout(model)
    for family in layout.families:
        if family.name == 'hfield_sphere':
            pairs = layout.pair_geom[family.pairs]
            hfields = make_convex(model).hfields
            params = make_contact_params(model)
            spans = {pair: (start, width) for entries in layout.candidates.values() for pair, start, width in entries}
            intervals = tuple(spans[pair] for pair in range(family.pairs.start, family.pairs.stop))
            rows = []
            for (hill, sphere), index, (start, _) in zip(pairs, layout.pair_id[family.pairs], intervals, strict=True):
                window = hfield_sphere_window(model, hill, sphere, index)
                rows.append((hill, sphere, hfields[model.geom_dataid[hill]], model.geom_size[sphere, 0],
                             params.margin[start] + params.gap[start], window))
            return family, intervals, tuple(rows)
    return None


def tables(model):
    return model.cache((BINDING.segment, 'tables'), lambda: _build(model))
