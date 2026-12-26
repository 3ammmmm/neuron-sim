"""Field contract shared by implementations of monolithic CG."""

from neuron_sim.types import Binding

BINDING = Binding('solve_cg', ('M', 'qfrc_smooth', 'qacc_smooth', 'qacc_warmstart', 'efc_J', 'efc_D',
                               'efc_aref', 'efc_frictionloss', 'efc_active', 'contact_friction', 'flags',
                               'overflow_count'),
                  ('qacc', 'qfrc_constraint', 'efc_force', 'solver_niter', 'flags', 'overflow_count'))
