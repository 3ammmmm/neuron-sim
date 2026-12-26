"""Reserved candidate intervals and geometry for height field–convex pairs.

Each pair row is (hill, solid, field, hull, window). A field of at most four prisms has window None: the
pair owns the fixed interval of the layout and its slots follow the global prism order. A larger field has
a window of (rows, cols) cells from runtime.layout_contact.hfield_convex_window: the pair owns
2 * rows * cols slots, and slot 2 * (r * cols + c) + t holds triangle t of window cell (r, c).
A box that carries an analytic cone has window CONE (an empty tuple) on any field: narrowphase_cone writes
the contact of that pair into its fixed slots, so this stage only marks those slots inactive.
"""

from neuron_sim.runtime.layout_contact import cone_carrier, hfield_convex_window, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.types import Binding

STAGES = ('mj_kinematics',)
CONE = ()
_CAND = ('cand_dist', 'cand_pos', 'cand_frame')
BINDING = Binding(
    'narrowphase_hfield_convex',
    ('geom_xpos', 'geom_xmat', *_CAND, 'pair_hit', 'flags', 'overflow_count'),
    (*_CAND, 'contact_dist', 'contact_pos', 'contact_frame', 'contact_geom', 'contact_dim',
     'contact_includemargin', 'contact_friction', 'contact_solref', 'contact_solreffriction', 'contact_solimp',
     'contact_cand', 'ncon', 'flags', 'overflow_count'),
)


def _build(model):
    layout = make_contact_layout(model)
    family = next((item for item in layout.families if item.name == 'hfield_convex'), None)
    if family is None:
        return None
    geometry = make_convex(model)
    params = make_contact_params(model)
    spans = {pair: (start, width) for entries in layout.candidates.values() for pair, start, width in entries}
    intervals = []
    rows = []
    for pair in range(family.pairs.start, family.pairs.stop):
        hill, solid = layout.pair_geom[pair]
        field = geometry.hfields[model.geom_dataid[hill]]
        window = hfield_convex_window(model, hill, solid, layout.pair_id[pair])
        start, width = spans[pair]
        if cone_carrier(model, solid):
            intervals.append((start, width))
            rows.append((hill, solid, field, geometry.hulls[geometry.geom_convex[solid]], CONE))
            continue
        if window is None:
            nrow, ncol = field.hfield_data.shape
            required = 2 * (nrow - 1) * (ncol - 1)
            if required > width:
                raise ValueError(f'hfield_convex pair {pair}: {nrow}x{ncol} requires {required} prism slots, '
                                 f'layout provides {width}')
        elif width != 2 * window[0] * window[1]:
            raise ValueError(f'hfield_convex pair {pair}: window {window[0]}x{window[1]} requires '
                             f'{2 * window[0] * window[1]} prism slots, layout provides {width}')
        if params.margin[start] + params.gap[start] != 0:
            raise NotImplementedError(f'hfield_convex pair {pair}: contacts requires zero margin + gap')
        intervals.append((start, width))
        rows.append((hill, solid, field, geometry.hulls[geometry.geom_convex[solid]], window))
    return family, tuple(intervals), tuple(rows)


def tables(model):
    """Return (family, intervals, rows) of the height-field/convex pairs, or None without such pairs."""
    return model.cache((BINDING.segment, 'tables'), lambda: _build(model))
