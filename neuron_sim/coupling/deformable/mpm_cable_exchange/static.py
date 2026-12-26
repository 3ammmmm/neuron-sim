"""Cable exchange tensor ports. Grid geometry and topology are shared model inputs."""

from neuron_sim.types import Binding

STAGES = ()

BINDING = Binding(
    'mpm_cable_exchange',
    ('position', 'velocity', 'inv_mass', 'coordinate', 'grid_mass', 'grid_velocity', 'node_index', 'weight',
     'neighbor_valid', 'axial_gain', 'transverse_gain', 'axial_limit', 'transverse_limit', 'fixed', 'sample_valid'),
    ('sample_position', 'sample_velocity', 'material_velocity', 'sample_impulse', 'grid_impulse',
     'node_impulse', 'reaction', 'grid_velocity', 'velocity'),
)

TRANSFER_BINDING = Binding(
    'mpm_cable_transfer',
    ('position', 'mass', 'velocity', 'valid', 'cable_position', 'cable_velocity', 'inv_mass', 'coordinate',
     'coefficient', 'fixed', 'sample_valid'),
    ('sample_position', 'sample_velocity', 'material_velocity', 'sample_impulse', 'grid_mass', 'grid_momentum',
     'grid_impulse', 'grid_velocity', 'node_impulse', 'reaction', 'cable_velocity', 'particle_velocity'),
)
