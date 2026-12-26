"""Shared contract for the complete contact assembly pass."""

from neuron_sim.types import Binding

STAGES = ('mj_kinematics',)
BINDING = Binding('contact_assemble', ('geom_xpos', 'geom_xmat', 'flags', 'overflow_count'),
                  ('pair_hit', 'broadphase_geom', 'cand_dist', 'cand_pos', 'cand_frame',
                   'contact_dist', 'contact_pos', 'contact_frame', 'contact_geom', 'contact_includemargin',
                   'contact_friction', 'contact_solref', 'contact_solreffriction', 'contact_solimp',
                   'contact_dim', 'contact_cand', 'ncon', 'flags', 'overflow_count'))
