"""Model-only capsule–hull inputs in candidate slot order."""

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.types import Binding, EnableBit, GeomType

STAGES = ('mj_kinematics',)
# MuJoCo C's multi-contact (engine_collision_gjk.c, mjEDGE_TOL): a capsule edge against a face gives a second contact
# only when the capsule axis is that close to perpendicular to the face normal, |cos| < 0.0888 (about 5.1 degrees
# from parallel to the face); otherwise the deeper clipped point is the one contact.
EDGE_TOL = 0.0888
_CAND = ('cand_dist', 'cand_pos', 'cand_frame')
BINDING = Binding(
    'narrowphase_capsule_convex',
    ('geom_xpos', 'geom_xmat', *_CAND, 'pair_hit', 'flags', 'overflow_count'),
    (*_CAND, 'contact_dist', 'contact_pos', 'contact_frame', 'contact_cand', 'contact_geom', 'contact_dim',
     'contact_includemargin', 'contact_friction', 'contact_solref', 'contact_solreffriction', 'contact_solimp',
     'ncon', 'flags', 'overflow_count'),
)


def _build(model):
    layout = make_contact_layout(model)
    for family in layout.families:
        if family.name != 'capsule_convex':
            continue
        if model.opt.enableflags & EnableBit.SPECULATIVE:
            raise NotImplementedError('capsule_convex: speculative collision detection')
        margin = make_contact_params(model).includemargin
        rows = []
        for index, (cap, convex) in enumerate(layout.pair_geom[family.pairs]):
            start = family.slots.start + 2 * index
            slots = slice(start, start + 2)
            box = model.geom_type[convex] == GeomType.BOX
            if box:
                shape = model.geom_size[convex]
            else:
                shapes = make_convex(model)
                shape = shapes.hulls[shapes.geom_convex[convex]]
            rows.append((slots, cap, convex, model.geom_size[cap], box, shape, margin[slots]))
        return tuple(rows)
    return ()


def tables(model):
    return model.cache((BINDING.segment, 'tables'), lambda: _build(model))
