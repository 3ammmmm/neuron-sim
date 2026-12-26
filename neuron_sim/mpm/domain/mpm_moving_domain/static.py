"""Standalone moving-domain transfer ports; grid dimensions are static."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'mpm_moving_domain',
    ('particle_position', 'half_axes', 'particle_mass', 'particle_velocity', 'affine', 'particle_valid',
     'frame', 'frame_out', 'dt'),
    ('local_position', 'local_half_axes', 'relative_velocity', 'relative_affine', 'node_index', 'neighbor_valid',
     'weight', 'weight_gradient', 'updated', 'grid_mass', 'grid_momentum', 'grid_velocity', 'relative_velocity_new',
     'relative_affine_new', 'local_position_new', 'particle_position', 'particle_velocity_new', 'particle_affine_new'),
)
