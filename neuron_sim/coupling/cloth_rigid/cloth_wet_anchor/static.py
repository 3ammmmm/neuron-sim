"""Tensor ports for the wet cloth and rigid anchor step."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'cloth_wet_anchor',
    ('reference', 'faces', 'moisture', 'alpha_warp', 'alpha_weft', 'warp', 'weft', 'shear',
     'position', 'velocity', 'mass', 'xpos', 'xquat', 'body_velocity', 'omega', 'body_mass', 'inertia',
     'bindings', 'weights', 'local_offset', 'stiffness', 'damping', 'dt', 'enabled', 'active',
     'fixed', 'body_fixed', 'external_force', 'body_force', 'body_torque'),
    ('stretch', 'reference_metric', 'strain', 'stress', 'energy', 'face_force', 'internal_force',
     'internal_reaction', 'valid', 'predicted_force', 'predicted_reaction', 'predicted_velocity',
     'predicted_position', 'target_position', 'target_velocity', 'point_position', 'point_velocity',
     'point_force', 'node_force', 'anchor_force', 'anchor_torque', 'total_force', 'reaction', 'velocity',
     'position', 'world_inertia', 'inv_inertia', 'inv_mass', 'body_velocity', 'omega', 'xpos', 'xquat'),
)
