from neuron_sim.contact.narrowphase.narrowphase_sdf.static import CAND, STAGES
from neuron_sim.types import Binding

BINDING = Binding(
    'narrowphase_capsule_cylinder',
    ('geom_xpos', 'geom_xmat', *CAND, 'pair_hit', 'flags', 'overflow_count'),
    (*CAND, 'contact_dist', 'contact_pos', 'contact_frame', 'contact_cand', 'contact_geom', 'contact_dim',
     'contact_includemargin', 'contact_friction', 'contact_solref', 'contact_solreffriction', 'contact_solimp',
     'ncon', 'flags', 'overflow_count'),
)
__all__ = ['BINDING', 'STAGES']
