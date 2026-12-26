"""Ordered tensor ports for the PBD–FEM interface projection."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'pbd_fem_interface',
    ('timestep', 'pbd_original', 'pbd_predicted', 'pbd_inv_mass', 'pbd_valid', 'pbd_nodes', 'pbd_weights',
     'fem_original', 'fem_predicted', 'fem_inv_mass', 'fem_valid', 'fem_nodes', 'fem_weights',
     'compliance', 'interface_valid', 'iterations', 'previous_multiplier', 'previous_valid',
     'previous_timestep', 'warm_start'),
    ('pbd_position', 'pbd_velocity', 'fem_position', 'fem_velocity', 'pbd_inv_effective_mass',
     'fem_inv_effective_mass', 'active', 'responsive', 'pbd_anchor', 'fem_anchor', 'residual',
     'multiplier_history', 'delta_multiplier', 'multiplier', 'history_valid'),
)
