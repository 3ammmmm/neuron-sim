"""Ports for a two-sided material-point attachment step."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'pbd_cloth_anchor',
    ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid',
     'cloth_position', 'cloth_velocity', 'cloth_acceleration', 'cloth_inv_mass', 'cloth_valid',
     'particle', 'face_nodes', 'weights', 'compliance', 'constraint_valid', 'constraint_id',
     'face_id', 'iterations', 'history'),
    ('predicted_position', 'predicted_cloth_position', 'position', 'cloth_position', 'velocity',
     'cloth_velocity', 'reaction', 'cloth_reaction', 'anchor', 'response', 'claimed_slot',
     'initial_multiplier', 'delta_multiplier', 'multiplier', 'history'),
)
