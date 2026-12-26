"""Shared tensor ports for the SPH/cloth velocity update."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'sph_cloth_pressure',
    ('pos', 'vel', 'mass', 'fluid_density', 'valid', 'node_pos', 'node_vel', 'node_mass', 'fixed',
     'triangles', 'sample_face', 'barycentric', 'surface_density', 'smoothing_length',
     'reference_density', 'pressure_coefficient', 'viscosity', 'dt'),
    ('face_area', 'face_normal', 'sample_area', 'sample_pos', 'sample_vel', 'pair_valid',
     'pair_density', 'pair_pressure_force', 'pair_viscosity_force', 'density_increment', 'density',
     'pressure', 'pressure_force', 'viscosity_force', 'force', 'sample_reaction', 'node_force',
     'fixed_reaction', 'vel', 'node_vel', 'bad_mass'),
)
