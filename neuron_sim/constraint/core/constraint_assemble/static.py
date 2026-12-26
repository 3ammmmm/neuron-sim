"""Data dependencies shared by constraint assembly backends."""

from neuron_sim.constraint.core.constraint_friction.static import BINDING as FRICTION
from neuron_sim.types import Binding

STAGES = ('mj_kinematics', 'mj_comPos', 'mj_tendon', 'mj_collision')

BINDING = Binding(
    'constraint_assemble',
    ('qvel', 'qpos', 'xpos', 'xmat', 'xquat', 'eq_active', 'site_xpos', 'cdof', 'subtree_com',
     'ten_length', 'ten_J', 'contact_dist', 'contact_pos', 'contact_frame', 'contact_geom', 'contact_cand',
     'contact_includemargin', 'contact_friction', 'contact_solref', 'contact_solreffriction', 'contact_solimp',
     *FRICTION.writes, 'cvel', 'cdof_dot'),
    (*FRICTION.writes, 'efc_D', 'efc_aref'),
)
